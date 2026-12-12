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

internal fun requireModelRef(ref: String): Pair<String, String?> {
    val (id, version) = splitModelRef(ref)
    requireSafeModelSegment("id", id)
    if (ref != id) requireSafeModelSegment("version", version.orEmpty())
    return id to version
}

/** One model location discovered from an S3 object key. */
data class StoredModel(
    val id: String,
    val version: String?,
    val snapshot: Boolean = false,
    val loadable: Boolean = false,
) {
    val ref: String get() = version?.let { "$id@$it" } ?: id
}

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
    suspend fun listModels(): List<StoredModel>

    suspend fun versions(modelId: String): List<StoredModel> = listModels().filter { it.id == modelId }

    suspend fun snapshot(
        model: StoredModel,
        cache: ModelCache,
        onSize: (Long) -> Unit,
        onBytes: (Long) -> Unit,
    ): ModelCache.Entry = error("Snapshot loading is unavailable for this store")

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
