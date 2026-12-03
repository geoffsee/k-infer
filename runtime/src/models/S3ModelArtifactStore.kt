package org.gsio.kkt.runtime

import aws.sdk.kotlin.services.s3.S3Client
import aws.sdk.kotlin.services.s3.model.GetObjectRequest
import aws.smithy.kotlin.runtime.content.writeToOutputStream
import java.io.ByteArrayOutputStream
import java.nio.file.Path

/** Reads the explicit index and versioned artifacts under the configured bucket/prefix. */
class S3ModelArtifactStore(
    private val config: ModelStoreConfig,
    environment: Map<String, String> = System.getenv(),
) : ModelArtifactStore {
    private val client: S3Client = config.createClient(environment)

    private fun key(vararg parts: String) = (listOf(config.prefix).filter { it.isNotEmpty() } + parts).joinToString("/")

    override suspend fun index(): ByteArray = small(key(MODEL_INDEX_KEY))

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
