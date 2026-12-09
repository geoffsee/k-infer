package org.gsio.kkt.runtime

import aws.sdk.kotlin.services.s3.S3Client
import aws.sdk.kotlin.services.s3.model.GetObjectRequest
import aws.sdk.kotlin.services.s3.model.ListObjectsV2Request
import aws.sdk.kotlin.services.s3.paginators.listObjectsV2Paginated
import aws.smithy.kotlin.runtime.content.writeToOutputStream
import java.io.ByteArrayOutputStream
import java.nio.file.Path

/** Lists models and reads versioned artifacts under the configured bucket/prefix. */
class S3ModelArtifactStore(
    private val config: ModelStoreConfig,
    environment: Map<String, String> = System.getenv(),
) : ModelArtifactStore {
    private val client: S3Client = config.createClient(environment)

    private fun key(vararg parts: String) = (listOf(config.prefix).filter { it.isNotEmpty() } + parts).joinToString("/")

    override suspend fun listModels(): List<StoredModel> = discover(null)

    override suspend fun versions(modelId: String): List<StoredModel> {
        requireSafeModelSegment("id", modelId)
        return discover(modelId)
    }

    private suspend fun discover(modelId: String?): List<StoredModel> {
        val root = if (config.prefix.isEmpty()) "" else "${config.prefix}/"
        val request =
            ListObjectsV2Request {
                bucket = config.bucket
                prefix = modelId?.let { "$root$it/" } ?: root
            }
        val found = mutableSetOf<StoredModel>()
        client.listObjectsV2Paginated(request).collect { page ->
            page.contents.orEmpty().forEach { item ->
                item.key
                    ?.removePrefix(root)
                    ?.let(::modelFromKey)
                    ?.let(found::add)
            }
        }
        return found
            // Loading rejects ids and versions that are not single safe segments, so listing hides them.
            .filter { isSafeModelSegment(it.id) && (it.version == null || isSafeModelSegment(it.version)) }
            .filter { modelId == null || it.id == modelId }
            .sortedWith(
                compareBy({ it.ref }, { it.snapshot }),
            ).distinctBy { it.ref }
            .map { model ->
                if (modelId != null || !model.snapshot || !isSafeModelSegment(model.id)) return@map model
                val compatible =
                    try {
                        supportsLfm(small(key(model.snapshotPath, "config.json")))
                    } catch (cancelled: kotlinx.coroutines.CancellationException) {
                        throw cancelled
                    } catch (_: Exception) {
                        false
                    }
                model.copy(loadable = compatible)
            }
    }

    override suspend fun snapshot(
        model: StoredModel,
        cache: ModelCache,
        onSize: (Long) -> Unit,
        onBytes: (Long) -> Unit,
    ): ModelCache.Entry {
        requireSafeModelSegment("id", model.id)
        model.version?.let { requireSafeModelSegment("version", it) }
        return S3LfmSnapshot(client, config.bucket, key(model.snapshotPath) + "/", model, onBytes).materialize(cache, onSize)
    }

    override suspend fun manifest(
        modelId: String,
        version: String,
    ): ByteArray {
        requireSafeModelSegment("id", modelId)
        requireSafeModelSegment("version", version)
        return small(key(modelId, version, MODEL_MANIFEST_NAME))
    }

    override suspend fun download(
        modelId: String,
        version: String,
        file: ModelArtifactFile,
        destination: Path,
        onBytes: (Long) -> Unit,
    ) {
        safeModelPath(file.path)
        client.getObject(request(key(modelId, version, "files", file.path))) { response ->
            val length = response.contentLength
            require(length == null || length == file.size) { "Remote size mismatch for ${file.path}: $length != ${file.size}" }
            val body = response.body ?: error("Empty body for ${file.path}")
            writeVerified(destination, file, onBytes) { out -> body.writeToOutputStream(out) }
        }
    }

    private suspend fun small(key: String): ByteArray =
        client.getObject(request(key)) { response ->
            val length = response.contentLength
            require(length == null || length <= MAX_MODEL_MANIFEST_BYTES) { "Object $key exceeds manifest size limit" }
            val buffer = ByteArrayOutputStream()
            response.body?.writeToOutputStream(VerifyingOutputStream(buffer, MAX_MODEL_MANIFEST_BYTES.toLong()))
            buffer.toByteArray()
        }

    private fun request(key: String) =
        GetObjectRequest {
            bucket = config.bucket
            this.key = key
        }

    override fun close() = client.close()
}

private const val NAMESPACED_REVISION_DEPTH = 3

private fun modelFromKey(key: String): StoredModel? {
    val parts = key.split('/')
    val folders = parts.dropLast(1)
    if (folders.isEmpty() || !folders.all(::isSafeModelSegment)) return null
    val marker = parts.last()
    return when {
        marker == MODEL_MANIFEST_NAME && folders.size == 2 -> StoredModel(folders.first(), folders.last())
        marker != "config.json" || folders.size > NAMESPACED_REVISION_DEPTH -> null
        folders.size == 1 -> StoredModel(folders.single(), null, snapshot = true)
        folders.size == NAMESPACED_REVISION_DEPTH && folders.last() == "files" -> null
        else -> StoredModel(folders.dropLast(1).joinToString("/"), folders.last(), snapshot = true)
    }
}

private val StoredModel.snapshotPath: String get() = listOfNotNull(id, version).joinToString("/")
