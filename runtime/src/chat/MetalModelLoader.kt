package org.gsio.kkt.runtime

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.transformWhile
import org.gsio.kkt.ModelLoadProgress
import java.nio.file.Path
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/** Local load progress operations exposed by [ChatService]. */
interface LocalModelLifecycle {
    fun modelLoadProgress(): ModelLoadProgress

    fun streamModelLoad(): Flow<ModelLoadProgress>

    fun cancelMetalLoad(): ModelLoadProgress
}

@Suppress("TooManyFunctions") // Retirement is part of the existing serialized load/close lifecycle.
internal class MetalModelLoader(
    private val config: RuntimeConfig,
    initialTritonMetal: TritonMetalService?,
    val createService: MetalServiceFactory = environmentServiceFactory,
) : LocalModelLifecycle {
    val tritonMetal = AtomicReference(initialTritonMetal)

    /** Remote identity of the loaded service, so a version change invalidates reuse. */
    val loadedRemote = AtomicReference<ProvisionedModel?>(null)
    val provisioner = ModelProvisioner(config.modelStore, ModelCache(ModelCache.defaultRoot()))
    val lastModelLoadMs = AtomicReference<Long?>(null)
    val loadGeneration = AtomicInteger(0)
    private val loadExecutor =
        Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "metal-model-loader").apply { isDaemon = true }
        }

    private val progressFlow =
        MutableStateFlow(
            when {
                initialTritonMetal != null -> {
                    ModelLoadProgress(
                        state = "ready",
                        stage = "done",
                        message = "Model `${initialTritonMetal.modelName}` ready.",
                        percent = 100,
                        modelName = initialTritonMetal.modelName,
                        totalBytes = initialTritonMetal.totalWeightBytes.takeIf { it > 0L },
                        bytesLoaded = initialTritonMetal.totalWeightBytes.takeIf { it > 0L },
                    )
                }

                else -> {
                    ModelLoadProgress(state = "idle")
                }
            },
        )

    override fun modelLoadProgress(): ModelLoadProgress = progressFlow.value

    /**
     * Emits the current snapshot, then subsequent updates until a non-loading state.
     */
    override fun streamModelLoad(): Flow<ModelLoadProgress> =
        progressFlow.transformWhile { progress ->
            emit(progress)
            progress.state == "loading"
        }

    override fun cancelMetalLoad(): ModelLoadProgress {
        val previous = progressFlow.value
        if (previous.state != "loading") {
            return previous
        }
        loadGeneration.incrementAndGet()
        val cancelled =
            previous.copy(
                state = "cancelled",
                message = "Load cancelled.",
                error = "Native Triton unload finishes after the in-flight call returns.",
                etaMs = null,
                stages =
                    previous.stages.map { stage ->
                        when (stage.state) {
                            "active" -> stage.copy(state = "failed")
                            "pending" -> stage.copy(state = "skipped")
                            else -> stage
                        }
                    },
            )
        publish(cancelled)
        return cancelled
    }

    fun publish(progress: ModelLoadProgress) {
        progressFlow.value = progress
    }

    fun requestMetalLoad(
        modelName: String?,
        modelRepositoryPath: String?,
        reason: String,
        version: String? = config.snapshot().modelVersion,
    ): String {
        val snap = config.snapshot()
        if (!wantsMetal(snap)) return unload()
        val repo =
            Path
                .of(modelRepositoryPath ?: config.modelRoot().toString())
                .toAbsolutePath()
                .normalize()
                .toString()
        val targetName = modelName?.takeIf { it.isNotBlank() }
        val current = tritonMetal.get()
        return when {
            matchesCurrent(current, targetName, repo, version) -> {
                "Using local model `${current!!.modelName}` from $repo."
            }

            else -> {
                startLoad(MetalLoadRequest(repo, targetName, version, reason))
            }
        }
    }

    private fun matchesCurrent(
        current: TritonMetalService?,
        name: String?,
        repo: String,
        version: String?,
    ): Boolean {
        if (current == null) return false
        val identityMatches = (name == null || current.modelName == name) && current.repositoryPath == repo
        val versionMatches = version == null || loadedRemote.get()?.version == version
        return identityMatches && versionMatches && progressFlow.value.state == "ready"
    }

    private fun startLoad(request: MetalLoadRequest): String {
        val generation = loadGeneration.incrementAndGet()
        val displayName = request.modelName ?: tritonMetal.get()?.modelName ?: "model"
        val builder = ModelLoadProgressBuilder(request.modelName ?: displayName)
        publish(builder.applyUpdate(TritonLoadUpdate("resolve", "Starting load of `$displayName`…", 1)))
        loadExecutor.execute { MetalLoadOperation(this, request, generation, builder).run() }
        return when (request.reason) {
            "settings" -> "Loading local Metal model `$displayName`…"
            else -> "Loading local Metal model…"
        }
    }

    private fun unload(): String {
        invalidate()
        // Detach immediately, but never block a settings caller that may also run generation
        // continuations. The serialized loader owns teardown until existing leases drain.
        tritonMetal.getAndSet(null)?.let(::retireService)
        loadedRemote.set(null)
        val message = "Cloud/echo backend selected; local Metal unloaded."
        publish(ModelLoadProgress(state = "skipped", stage = "done", message = message, percent = 100))
        return message
    }

    fun invalidate() {
        loadGeneration.incrementAndGet()
    }

    internal fun retireService(retired: AutoCloseable) {
        try {
            loadExecutor.execute { retired.close() }
        } catch (_: RejectedExecutionException) {
            // Rejection happens only after shutdown, so this caller is the only close owner.
            retired.close()
        }
    }

    fun close() {
        invalidate()
        // Keep queued retirement tasks: shutdownNow would discard their only close owner.
        loadExecutor.shutdown()
        tritonMetal.getAndSet(null)?.close()
        loadedRemote.set(null)
    }
}

internal data class MetalLoadRequest(
    val repository: String,
    val modelName: String?,
    val version: String?,
    val reason: String,
)

internal fun wantsMetal(snap: RuntimeConfig.State): Boolean =
    snap.preferredBackend == PreferredBackend.Auto || snap.preferredBackend == PreferredBackend.TritonMetal

/** Creates the native service; returns null when native Triton or the model cannot load. */
internal fun interface MetalServiceFactory {
    fun create(
        repository: String,
        modelName: String?,
        onProgress: TritonLoadProgress,
    ): TritonMetalService?
}

private val environmentServiceFactory =
    MetalServiceFactory { repository, modelName, onProgress ->
        TritonMetalService.tryCreateFromEnvironment(explicitModelRepo = repository, modelName = modelName, onProgress = onProgress)
    }
