package org.gsio.kkt.runtime

import aws.sdk.kotlin.services.s3.S3Client
import aws.sdk.kotlin.services.s3.model.GetObjectRequest
import aws.sdk.kotlin.services.s3.model.ListObjectsV2Request
import aws.sdk.kotlin.services.s3.paginators.listObjectsV2Paginated
import aws.smithy.kotlin.runtime.content.writeToOutputStream
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.nio.file.Files
import java.nio.file.Path
import aws.sdk.kotlin.services.s3.model.Object as S3Object

private const val MAX_SHARD_INDEX_BYTES = 16L * 1024 * 1024
private const val SNAPSHOT_METADATA_FILES = 4
private const val REVISION_HASH_LENGTH = 16
private const val SHARD_INDEX = "model.safetensors.index.json"

internal class S3LfmSnapshot(
    private val client: S3Client,
    private val bucket: String,
    private val prefix: String,
    private val model: StoredModel,
    private val onBytes: (Long) -> Unit,
) {
    private val objects = mutableMapOf<String, S3Object>()
    private val directories = mutableSetOf<String>()
    private val files = mutableListOf<ModelArtifactFile>()

    suspend fun materialize(
        cache: ModelCache,
        onSize: (Long) -> Unit,
    ): ModelCache.Entry {
        val request =
            ListObjectsV2Request {
                bucket = this@S3LfmSnapshot.bucket
                prefix = this@S3LfmSnapshot.prefix
                delimiter = "/"
            }
        client.listObjectsV2Paginated(request).collect { page ->
            for (obj in page.contents.orEmpty()) {
                val name = obj.key?.removePrefix(prefix) ?: continue
                if (isSafeModelSegment(name)) objects[name] = obj
            }
            for (child in page.commonPrefixes.orEmpty()) {
                child.prefix
                    ?.removePrefix(prefix)
                    ?.trimEnd('/')
                    ?.let { directories += it }
            }
        }
        requireMergedWeights()
        Files.createDirectories(cache.root)
        val staging = Files.createTempDirectory(cache.root, ".snapshot-")
        try {
            val configuration = fetch(staging, "config.json", MAX_MODEL_MANIFEST_BYTES.toLong())
            require(supportsLfm(Files.readAllBytes(configuration))) { "Unsupported LFM snapshot: ${model.ref}" }
            val needed = shards(staging) + "tokenizer.json"
            onSize(files.sumOf { it.size } + needed.sumOf { objectSize(it) })
            needed.forEach { fetch(staging, it) }
            return promote(staging, cache)
        } finally {
            Files.list(staging).use { paths -> paths.forEach(Files::delete) }
            Files.delete(staging)
        }
    }

    /**
     * The loader only reads the base weights, so an adapter left beside them would be served
     * silently as the base model under the fine-tune's name.
     */
    private fun requireMergedWeights() {
        val adapters = (directories + objects.keys).filter { it.startsWith("adapter") }.sorted()
        require(adapters.isEmpty()) {
            "Snapshot ${model.ref} contains an unapplied adapter (${adapters.joinToString()}); it would be served as " +
                "the base model. Merge the adapter into the base weights, re-quantize, and publish the merged snapshot."
        }
    }

    private suspend fun shards(staging: Path): Set<String> {
        if (SHARD_INDEX !in objects) return setOf("model.safetensors")
        val index = fetch(staging, SHARD_INDEX, MAX_SHARD_INDEX_BYTES)
        val weights =
            modelJson
                .parseToJsonElement(Files.readString(index))
                .jsonObject
                .getValue("weight_map")
                .jsonObject.values
                .map { it.jsonPrimitive.content }
                .toSortedSet()
        require(weights.size in 1..(MAX_MODEL_FILES - SNAPSHOT_METADATA_FILES) && weights.all(::validShard)) {
            "Invalid snapshot shard list for ${model.ref}"
        }
        return weights
    }

    private fun validShard(name: String) = isSafeModelSegment(name) && name.endsWith(".safetensors") && name in objects

    private fun objectSize(name: String) = requireNotNull(objects[name]?.size) { "Missing snapshot file: $name" }

    private suspend fun fetch(
        staging: Path,
        name: String,
        limit: Long = MAX_MODEL_FILE_BYTES,
    ): Path {
        val size = objectSize(name)
        require(size in 1..limit) { "Invalid snapshot file size: $name" }
        val path = staging.resolve(name)
        val request =
            GetObjectRequest {
                bucket = this@S3LfmSnapshot.bucket
                key = prefix + name
                ifMatch = objects.getValue(name).eTag
            }
        client.getObject(request) { response ->
            Files.newOutputStream(path).use { raw ->
                val out = VerifyingOutputStream(raw, size, onBytes)
                requireNotNull(response.body).writeToOutputStream(out)
                require(out.count == size) { "Truncated snapshot file: $name" }
                files += ModelArtifactFile("1/$name", size, out.sha256Hex())
            }
        }
        return path
    }

    private fun promote(
        staging: Path,
        cache: ModelCache,
    ): ModelCache.Entry {
        val config = staging.resolve("config.pbtxt")
        Files.writeString(config, snapshotTritonConfig(model.id))
        files += ModelArtifactFile("config.pbtxt", Files.size(config), fileSha256(config))
        val revision =
            model.version ?: sha256(files.sortedBy { it.path }.joinToString { it.sha256 }.encodeToByteArray()).take(REVISION_HASH_LENGTH)
        val manifest = ModelArtifactManifest(model.id, revision, "", files, mapOf("source" to model.ref))
        return cache.materialize(modelJson.encodeToString(manifest).encodeToByteArray()) { file, destination ->
            Files.move(staging.resolve(file.path.substringAfterLast('/')), destination)
        }
    }
}

internal fun supportsLfm(bytes: ByteArray): Boolean {
    val config = runCatching { modelJson.parseToJsonElement(bytes.decodeToString()) as? JsonObject }.getOrNull() ?: return false
    val quant = config["quantization_config"] as? JsonObject

    fun JsonObject.text(key: String) = (get(key) as? JsonPrimitive)?.content
    return config.text("model_type") == "lfm2_moe" &&
        (
            quant?.text("quant_algo") == "NVFP4" ||
                (quant == null && (config.text("dtype") ?: config.text("torch_dtype")) == "bfloat16")
        )
}

private fun snapshotTritonConfig(name: String) =
    """
    name: "$name"
    backend: "cuda"
    max_batch_size: 0
    input [
      { name: "PROMPT" data_type: TYPE_STRING dims: [1] },
      { name: "MAX_TOKENS" data_type: TYPE_INT32 dims: [1] optional: true },
      { name: "TEMPERATURE" data_type: TYPE_FP32 dims: [1] optional: true }
    ]
    output [
      { name: "REPLY" data_type: TYPE_STRING dims: [1] },
      { name: "METRICS" data_type: TYPE_STRING dims: [1] }
    ]
    instance_group [{ count: 1 kind: KIND_CPU }]
    parameters { key: "task" value: { string_value: "chat" } }
    """.trimIndent()
