package org.gsio.kkt.runtime

import kotlinx.coroutines.runBlocking
import java.nio.file.Path

private const val IMAGE_WARMUP_SIZE = 64

/** One generation of the serialized load pipeline; stale generations never advertise ready. */
internal class MetalLoadOperation(
    private val loader: MetalModelLoader,
    private val request: MetalLoadRequest,
    private val generation: Int,
    private val builder: ModelLoadProgressBuilder,
) {
    fun run() {
        if (cancelled()) return
        loader.tritonMetal.getAndSet(null)?.close()
        loader.loadedRemote.set(null)
        val provisioned = provision()
        if (provisioned.isSuccess) load(provisioned.getOrNull())
    }

    private fun load(remote: ProvisionedModel?) {
        if (remote != null) {
            if (cancelled()) return
            loader.loadedRemote.set(remote)
        }
        val created = create(remote)
        if (cancelled()) {
            created?.close()
        } else if (created == null) {
            builder.error = builder.snapshot("failed").message
            fail(builder.error ?: "Could not load local model from ${request.repository}.")
        } else if (warmup(created)) {
            if (cancelled()) {
                created.close()
            } else {
                ready(created)
            }
        }
    }

    // Provisioning is an asynchronous boundary: all failures must become visible load progress.
    @Suppress("TooGenericExceptionCaught")
    private fun provision(): Result<ProvisionedModel?> =
        try {
            Result.success(
                loader.provisioner.provision(
                    localRepository = Path.of(request.repository),
                    modelName = request.modelName,
                    version = request.version,
                    allowDownload = request.reason != "startup",
                    onProgress = { if (!cancelled()) loader.publish(builder.applyUpdate(it)) },
                    cancelled = ::cancelled,
                ),
            )
        } catch (error: Throwable) {
            if (!cancelled()) {
                builder.error = error.message ?: "Model provisioning failed."
                fail(builder.error)
            }
            Result.failure(error)
        }

    private fun create(remote: ProvisionedModel?): TritonMetalService? =
        loader.createService.create(
            repository = (remote?.repository ?: Path.of(request.repository)).toAbsolutePath().toString(),
            modelName = remote?.modelName ?: request.modelName,
            onProgress =
                TritonLoadProgress { update ->
                    if (!cancelled()) {
                        loader.publish(
                            builder.applyUpdate(update).copy(
                                modelName = request.modelName ?: builder.snapshot("loading").modelName,
                            ),
                        )
                    }
                },
        )

    // Native/JNI can throw Errors as well as Exceptions; close the new service on any warmup failure.
    @Suppress("TooGenericExceptionCaught")
    private fun warmup(created: TritonMetalService): Boolean {
        loader.publish(
            builder
                .applyUpdate(
                    TritonLoadUpdate(
                        stage = "warmup",
                        message = "Warming up `${created.modelName}`…",
                        percent = 95,
                        totalBytes = created.totalWeightBytes.takeIf { it > 0L },
                        bytesLoaded = created.totalWeightBytes.takeIf { it > 0L },
                    ),
                ).copy(modelName = created.modelName),
        )
        return try {
            runBlocking {
                if (created.supportsRerank) created.score(listOf(Qwen3Rerank.composePrompt("warmup", "warmup")))
                if (created.supportsEmbeddings) created.embed(listOf("warmup"))
                if (created.supportsChatGeneration) {
                    created.generateWithMetrics(
                        promptOrChatMl = "<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n",
                        maxTokens = 1,
                        temperature = 0.0f,
                        includeMetrics = false,
                    )
                }
                if (created.supportsImages) {
                    created.generateImage("warmup", width = IMAGE_WARMUP_SIZE, height = IMAGE_WARMUP_SIZE, steps = 1)
                }
                check(
                    listOf(
                        created.supportsRerank,
                        created.supportsEmbeddings,
                        created.supportsChatGeneration,
                        created.supportsImages,
                    ).any { it },
                ) {
                    "Model config declares no supported inference output (EMBEDDING, SCORE, REPLY, or IMAGE)"
                }
            }
            true
        } catch (error: Throwable) {
            created.close()
            if (!cancelled()) {
                builder.error = error.message ?: "Warmup inference failed."
                fail("Model loaded but warmup failed.", created.modelName)
            }
            false
        }
    }

    private fun ready(created: TritonMetalService) {
        created.primaryArtifact = loader.loadedRemote.get()
        loader.tritonMetal.set(created)
        val elapsed = builder.elapsedMs()
        loader.lastModelLoadMs.set(elapsed)
        loader.publish(
            builder
                .snapshot(
                    state = "ready",
                    overrideMessage = "Model `${created.modelName}` ready.",
                    lastLoadMs = elapsed,
                ).copy(
                    modelName = created.modelName,
                    totalBytes = created.totalWeightBytes.takeIf { it > 0L },
                    bytesLoaded = created.totalWeightBytes.takeIf { it > 0L },
                    percent = 100,
                ),
        )
    }

    private fun fail(
        message: String?,
        modelName: String? = null,
    ) {
        val progress = builder.snapshot("failed", overrideMessage = message, lastLoadMs = builder.elapsedMs())
        loader.publish(if (modelName == null) progress else progress.copy(modelName = modelName))
    }

    private fun cancelled(): Boolean = generation != loader.loadGeneration.get()
}
