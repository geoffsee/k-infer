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
        val matches = runBlocking { remote.versions(name) }.filter { version == null || it.version == version }
        require(matches.size <= 1) { "Multiple versions of `$name` are available; select a version explicitly" }
        val selected = matches.singleOrNull()
        if (selected?.snapshot == true) {
            val entry =
                cache.loadSnapshot(selected) {
                    runBlocking {
                        remote.snapshot(
                            selected,
                            cache,
                            { bytes -> progress.start(name, selected.version, bytes) },
                            progress::addBytes,
                        )
                    }
                }
            if (version == null && selected.version != null) cache.recordDefault(name, entry.manifest.version)
            return entry.provisioned()
        }
        val resolved = version ?: requireNotNull(selected?.version) { "No published artifact or compatible snapshot for `$name`" }
        val entry = publishedArtifact(remote, name, resolved, progress)
        if (version == null) cache.recordDefault(name, resolved)
        return entry.provisioned()
    }

    private fun publishedArtifact(
        remote: ModelArtifactStore,
        name: String,
        resolved: String,
        progress: DownloadProgress,
    ): ModelCache.Entry {
        cache.find(name, resolved)?.let { return it }
        val bytes = runBlocking { remote.manifest(name, resolved) }
        val manifest = ModelArtifacts.parseManifest(bytes)
        require(manifest.modelId == name && manifest.version == resolved) {
            "Model artifact identity mismatch: expected $name@$resolved, got ${manifest.modelId}@${manifest.version}"
        }
        progress.start(name, resolved, manifest.totalBytes)
        return cache.materialize(bytes) { file, destination ->
            progress.checkCancelled()
            runBlocking {
                remote.download(name, resolved, file, destination, progress::addBytes)
            }
        }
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
        version: String?,
        bytes: Long,
    ) {
        total = bytes
        val ref = version?.let { "$name@$it" } ?: name
        label = "Downloading `$ref` (${ModelWeightInventory.formatBytes(total)})…"
        onProgress(TritonLoadUpdate("resolve", label, DOWNLOAD_INITIAL_PERCENT, totalBytes = total, bytesLoaded = 0L))
    }

    fun checkCancelled() {
        if (cancelled()) throw CancellationException("Model download cancelled")
    }

    fun addBytes(bytes: Long) {
        done += bytes
        checkCancelled()
        if (total == 0L) return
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
