package org.gsio.kkt.runtime

import kotlinx.coroutines.runBlocking
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.CancellationException

/** A local Triton repository Triton can load without knowing where it came from. */
data class ProvisionedModel(
    val repository: Path,
    val modelName: String,
    val version: String,
    val manifestHash: String,
)

/**
 * Resolves a model selection to local files. Precedence: an unversioned model already in the
 * explicit local repository, then a verified cache entry, then a download (only when allowed).
 */
class ModelProvisioner(
    val store: ModelStoreConfig?,
    val cache: ModelCache,
    private val openStore: (ModelStoreConfig) -> ModelArtifactStore = { S3ModelArtifactStore(it) },
) {
    /**
     * Returns null when the selection should use the existing local-repository load path.
     * Preserves the public callbacks and named arguments used by existing loaders.
     */
    @Suppress("LongParameterList")
    fun provision(
        localRepository: Path,
        modelName: String?,
        version: String?,
        allowDownload: Boolean,
        onProgress: (TritonLoadUpdate) -> Unit = {},
        cancelled: () -> Boolean = { false },
    ): ProvisionedModel? {
        val name = modelName?.takeIf { it.isNotBlank() }
        if (name == null || usesLocalRepository(localRepository, name, version) || !isSafeModelSegment(name)) return null
        val known = version ?: cache.defaultVersion(name)
        val cached = known?.let { cache.find(name, it) }
        return when {
            cached != null -> {
                cached.provisioned()
            }

            store == null -> {
                require(version == null) { "Model `$name@$version` is not cached and no model store is configured" }
                null
            }

            else -> {
                check(allowDownload) {
                    "Model `$name` is not cached. Select it through /settings to download it from the model store."
                }
                onProgress(TritonLoadUpdate("resolve", "Resolving `$name`…", 2))
                openStore(store).use { remote -> provisionRemote(remote, name, version, DownloadProgress(onProgress, cancelled)) }
            }
        }
    }

    private fun usesLocalRepository(
        repository: Path,
        name: String,
        version: String?,
    ): Boolean = version == null && Files.isRegularFile(repository.resolve(name).resolve("config.pbtxt"))

    private fun provisionRemote(
        remote: ModelArtifactStore,
        name: String,
        version: String?,
        progress: DownloadProgress,
    ): ProvisionedModel {
        val resolved =
            version ?: runBlocking {
                val matches = remote.listModels().filter { it.id == name && !it.snapshot }
                require(matches.isNotEmpty()) { "No published artifact for `$name` in the configured bucket prefix" }
                require(matches.size == 1) { "Multiple versions of `$name` are available; select a version explicitly" }
                requireNotNull(matches.single().version)
            }
        cache.find(name, resolved)?.let {
            if (version == null) cache.recordDefault(name, resolved)
            return it.provisioned()
        }
        val bytes = runBlocking { remote.manifest(name, resolved) }
        val manifest = ModelArtifacts.parseManifest(bytes)
        require(manifest.modelId == name && manifest.version == resolved) {
            "Model artifact identity mismatch: expected $name@$resolved, got ${manifest.modelId}@${manifest.version}"
        }
        progress.start(name, resolved, manifest.totalBytes)
        val entry =
            cache.materialize(bytes) { file, destination ->
                progress.checkCancelled()
                runBlocking {
                    remote.download(name, resolved, file, destination, progress::addBytes)
                }
            }
        if (version == null) cache.recordDefault(name, resolved)
        return entry.provisioned()
    }

    private fun ModelCache.Entry.provisioned() = ProvisionedModel(repository, manifest.modelId, manifest.version, manifestHash)
}

private const val DOWNLOAD_INITIAL_PERCENT = 3
private const val DOWNLOAD_PERCENT_RANGE = 4
private const val DOWNLOAD_REPORT_INTERVAL_NS = 200_000_000L

private class DownloadProgress(
    private val onProgress: (TritonLoadUpdate) -> Unit,
    private val cancelled: () -> Boolean,
) {
    private var total = 0L
    private var done = 0L
    private var lastReport = 0L
    private var label = ""

    fun start(
        name: String,
        version: String,
        bytes: Long,
    ) {
        total = bytes
        label = "Downloading `$name@$version` (${ModelWeightInventory.formatBytes(total)})…"
        onProgress(TritonLoadUpdate("resolve", label, DOWNLOAD_INITIAL_PERCENT, totalBytes = total, bytesLoaded = 0L))
    }

    fun checkCancelled() {
        if (cancelled()) throw CancellationException("Model download cancelled")
    }

    fun addBytes(bytes: Long) {
        done += bytes
        checkCancelled()
        val now = System.nanoTime()
        if (now - lastReport > DOWNLOAD_REPORT_INTERVAL_NS || done == total) {
            lastReport = now
            val percent =
                DOWNLOAD_INITIAL_PERCENT +
                    if (total > 0) (DOWNLOAD_PERCENT_RANGE * done / total).toInt() else DOWNLOAD_PERCENT_RANGE
            onProgress(TritonLoadUpdate("resolve", label, percent, totalBytes = total, bytesLoaded = done))
        }
    }
}
