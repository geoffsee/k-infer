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
    /** Returns null when the selection should use the existing local-repository load path. */
    fun provision(
        localRepository: Path,
        modelName: String?,
        version: String?,
        allowDownload: Boolean,
        onProgress: (TritonLoadUpdate) -> Unit = {},
        cancelled: () -> Boolean = { false },
    ): ProvisionedModel? {
        val name = modelName?.takeIf { it.isNotBlank() } ?: return null
        if (version == null && Files.isRegularFile(localRepository.resolve(name).resolve("config.pbtxt"))) return null
        if (!isSafeModelSegment(name)) return null
        val known = version ?: cache.defaultVersion(name)
        if (known != null) cache.find(name, known)?.let { return it.provisioned() }
        val config =
            store ?: run {
                require(version == null) { "Model `$name@$version` is not cached and no model store is configured" }
                return null
            }
        check(allowDownload) {
            "Model `$name` is not cached. Select it through /settings to download it from the model store."
        }
        onProgress(TritonLoadUpdate("resolve", "Reading model-store index for `$name`…", 2))
        return openStore(config).use { remote ->
            val resolved = version ?: ModelArtifacts.parseIndex(runBlocking { remote.index() }).resolveVersion(name, null)
            cache.find(name, resolved)?.let {
                if (version == null) cache.recordDefault(name, resolved)
                return@use it.provisioned()
            }
            val bytes = runBlocking { remote.manifest(name, resolved) }
            val manifest = ModelArtifacts.parseManifest(bytes)
            require(manifest.modelId == name && manifest.version == resolved) {
                "Model artifact identity mismatch: expected $name@$resolved, got ${manifest.modelId}@${manifest.version}"
            }
            val total = manifest.totalBytes
            var done = 0L
            var lastReport = 0L
            val label = "Downloading `$name@$resolved` (${ModelWeightInventory.formatBytes(total)})…"
            onProgress(TritonLoadUpdate("resolve", label, 3, totalBytes = total, bytesLoaded = 0L))
            val entry =
                cache.materialize(bytes) { file, destination ->
                    if (cancelled()) throw CancellationException("Model download cancelled")
                    runBlocking {
                        remote.download(name, resolved, file, destination) { n ->
                            done += n
                            if (cancelled()) throw CancellationException("Model download cancelled")
                            val now = System.nanoTime()
                            if (now - lastReport > 200_000_000L || done == total) {
                                lastReport = now
                                val percent = 3 + if (total > 0) (4 * done / total).toInt() else 4
                                onProgress(TritonLoadUpdate("resolve", label, percent, totalBytes = total, bytesLoaded = done))
                            }
                        }
                    }
                }
            if (version == null) cache.recordDefault(name, resolved)
            entry.provisioned()
        }
    }

    private fun ModelCache.Entry.provisioned() = ProvisionedModel(repository, manifest.modelId, manifest.version, manifestHash)
}
