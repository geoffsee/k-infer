package org.gsio.kkt.runtime

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.OutputStream
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption.CREATE_NEW
import java.nio.file.StandardOpenOption.WRITE
import java.security.MessageDigest

internal const val MAX_MODEL_MANIFEST_BYTES = 1024 * 1024
internal const val MAX_MODEL_FILES = 10_000
internal const val MAX_MODEL_FILE_BYTES = 128L * 1024 * 1024 * 1024
internal const val MODEL_INDEX_KEY = "model-store.json"
internal const val MODEL_MANIFEST_NAME = "artifact.json"

private const val MAX_SEGMENT_LENGTH = 128
private const val ASCII_LIMIT = 128
private const val MAX_ARTIFACT_PATH_LENGTH = 512

private val sha256Pattern = Regex("[0-9a-f]{64}")
internal val modelJson = Json { ignoreUnknownKeys = false }

/** A single path segment usable as a model ID, version, or prefix part. */
internal fun isSafeModelSegment(value: String): Boolean =
    value.isNotEmpty() && value.length <= MAX_SEGMENT_LENGTH && value != "." && value != ".." &&
        value.all { (it.isLetterOrDigit() && it.code < ASCII_LIMIT) || it in "._-" } && !value.startsWith(".")

internal fun requireSafeModelSegment(
    kind: String,
    value: String,
) = require(isSafeModelSegment(value)) { "Unsafe model $kind: '$value'" }

/** Splits `id@version` (as listed by `/v1/models`) into its parts. */
internal fun splitModelRef(ref: String): Pair<String, String?> {
    val at = ref.indexOf('@')
    return if (at < 0) ref to null else ref.substring(0, at) to ref.substring(at + 1).takeIf { it.isNotEmpty() }
}

/** `<prefix>/model-store.json`: explicit model/version listing. No version is inferred from S3 listings. */
@Serializable
data class ModelIndex(
    val models: List<ModelIndexEntry>,
) {
    fun resolveVersion(
        modelId: String,
        requested: String?,
    ): String {
        val model =
            models.singleOrNull { it.id == modelId }
                ?: throw IllegalArgumentException("Model `$modelId` is not in the model-store index")
        if (requested != null) {
            require(model.versions.any { it.version == requested }) { "Model `$modelId` has no version `$requested` in the index" }
            return requested
        }
        val defaults = model.versions.filter { it.default }
        require(defaults.size == 1) { "Model `$modelId` has no single default version; select a version explicitly" }
        return defaults.single().version
    }

    fun validate() {
        require(models.map { it.id }.toSet().size == models.size) { "Duplicate model IDs in index" }
        models.forEach { m ->
            requireSafeModelSegment("id", m.id)
            m.versions.forEach { requireSafeModelSegment("version", it.version) }
            require(
                m.versions
                    .map { it.version }
                    .toSet()
                    .size == m.versions.size,
            ) { "Duplicate versions for `${m.id}`" }
        }
    }
}

@Serializable
data class ModelIndexEntry(
    val id: String,
    val versions: List<ModelIndexVersion>,
)

@Serializable
data class ModelIndexVersion(
    val version: String,
    val default: Boolean = false,
)

/** `<prefix>/<id>/<version>/artifact.json`: immutable description of one model version. */
@Serializable
data class ModelArtifactManifest(
    val modelId: String,
    val version: String,
    val createdAt: String,
    val files: List<ModelArtifactFile>,
    val metadata: Map<String, String> = emptyMap(),
) {
    val totalBytes: Long get() = files.sumOf { it.size }

    fun validate() {
        requireSafeModelSegment("id", modelId)
        requireSafeModelSegment("version", version)
        require(files.isNotEmpty() && files.size <= MAX_MODEL_FILES) { "Model artifact must list 1..$MAX_MODEL_FILES files" }
        val paths = files.map { it.path }
        require(paths.toSet().size == paths.size) { "Duplicate model artifact paths" }
        require("config.pbtxt" in paths) { "Model artifact must contain config.pbtxt" }
        files.forEach { f ->
            safeModelPath(f.path)
            require(f.size in 0..MAX_MODEL_FILE_BYTES) { "Model file size out of bounds: ${f.path}" }
            require(sha256Pattern.matches(f.sha256)) { "Model file needs a lowercase SHA-256: ${f.path}" }
        }
        val dirs = paths.flatMap { p -> p.split('/').dropLast(1).runningReduce { a, b -> "$a/$b" } }.toSet()
        require(paths.none { it in dirs }) { "Model artifact path is both a file and a directory" }
    }
}

@Serializable
data class ModelArtifactFile(
    val path: String,
    val size: Long,
    val sha256: String,
)

internal fun safeModelPath(value: String): Path {
    require(value.length <= MAX_ARTIFACT_PATH_LENGTH && !value.startsWith('/') && value.split('/').all(::isSafeModelSegment)) {
        "Unsafe model artifact path: $value"
    }
    return Path.of(value)
}

object ModelArtifacts {
    fun parseIndex(bytes: ByteArray): ModelIndex {
        require(bytes.size <= MAX_MODEL_MANIFEST_BYTES) { "Model-store index exceeds size limit" }
        return modelJson.decodeFromString<ModelIndex>(bytes.decodeToString()).also { it.validate() }
    }

    fun parseManifest(bytes: ByteArray): ModelArtifactManifest {
        require(bytes.size <= MAX_MODEL_MANIFEST_BYTES) { "Model artifact manifest exceeds size limit" }
        return modelJson.decodeFromString<ModelArtifactManifest>(bytes.decodeToString()).also { it.validate() }
    }
}

/** Counts, bounds, and hashes bytes as they stream to [delegate]. */
internal class VerifyingOutputStream(
    private val delegate: OutputStream,
    private val limit: Long,
    private val onBytes: (Long) -> Unit = {},
) : OutputStream() {
    private val digest = MessageDigest.getInstance("SHA-256")
    var count = 0L
        private set

    override fun write(b: Int) = write(byteArrayOf(b.toByte()), 0, 1)

    override fun write(
        b: ByteArray,
        off: Int,
        len: Int,
    ) {
        require(count + len <= limit) { "Remote object exceeds its declared size" }
        delegate.write(b, off, len)
        digest.update(b, off, len)
        count += len
        onBytes(len.toLong())
    }

    override fun flush() = delegate.flush()

    override fun close() = delegate.close()

    fun sha256Hex(): String = digest.digest().joinToString("") { "%02x".format(it) }
}

/** Remote artifact source. Knows nothing about credentials resolution, caching, or Triton. */
interface ModelArtifactStore : AutoCloseable {
    suspend fun index(): ByteArray

    suspend fun manifest(
        modelId: String,
        version: String,
    ): ByteArray

    /** Streams [file] to the new file [destination], verifying exact size and SHA-256. */
    suspend fun download(
        modelId: String,
        version: String,
        file: ModelArtifactFile,
        destination: Path,
        onBytes: (Long) -> Unit,
    )

    override fun close() {}
}

/** Writes an already-open stream to [destination] and verifies it against [file]. */
internal inline fun writeVerified(
    destination: Path,
    file: ModelArtifactFile,
    noinline onBytes: (Long) -> Unit,
    copy: (OutputStream) -> Unit,
) {
    Files.newOutputStream(destination, CREATE_NEW, WRITE).use { raw ->
        val out = VerifyingOutputStream(raw, file.size, onBytes)
        copy(out)
        require(out.count == file.size) { "Truncated model file: ${file.path}" }
        require(out.sha256Hex() == file.sha256) { "Model file integrity failure: ${file.path}" }
    }
}
