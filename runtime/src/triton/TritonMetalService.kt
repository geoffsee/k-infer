package org.gsio.kkt.runtime

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.IntPointer
import org.bytedeco.javacpp.LongPointer
import org.bytedeco.javacpp.Pointer
import org.bytedeco.javacpp.PointerPointer
import org.bytedeco.javacpp.SizeTPointer
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ApiVersion
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ErrorDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestAddRequestedOutput
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_MEMORY_CPU
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_MODEL_CONTROL_EXPLICIT
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_MessageDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_MessageSerializeToJson
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ResponseAllocatorDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ResponseAllocatorNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerIsReady
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerModelConfig
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerModelIsReady
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetBackendDirectory
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetLogInfo
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetModelControlMode
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetModelRepositoryPath
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetStartupModel
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetStrictReadiness
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Error
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Message
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocator
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocatorAllocFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocatorReleaseFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Server
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ServerOptions
import org.slf4j.LoggerFactory
import java.nio.file.Path
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import kotlin.time.Duration.Companion.seconds

private const val TRITON_DEFAULT_MAX_TOKENS = 96

private const val TRITON_DEFAULT_IMAGE_SIZE = 512

private const val TRITON_DEFAULT_IMAGE_STEPS = 4

private const val TRITON_GENERATE_TIMEOUT_SECONDS = 180L

private const val TRITON_IMAGE_TIMEOUT_SECONDS = 300L

private const val DEFAULT_MODEL_IDLE_SECONDS = 300L

private const val IDLE_CHECK_SECONDS = 15L

private const val SERVICE_CLOSED = "The selected Triton service has closed"

data class TritonMetalStatus(
    val apiVersion: String,
    val serverReady: Boolean,
    val modelName: String,
    val modelReady: Boolean,
    val modelRepositoryPath: String,
    val backendDirectoryPath: String,
    val jniLoaderMs: Double = 0.0,
    val tritonServerNewMs: Double = 0.0,
)

data class TritonGenerationResult(
    val reply: String,
    val metricsJson: String?,
    val jniRoundTripMs: Double,
)

data class TritonEmbedResult(
    val embeddings: List<FloatArray>,
    val jniRoundTripMs: Double,
)

internal data class TritonScoreResult(
    val scores: List<Float>,
    val jniRoundTripMs: Double,
)

data class TritonImageResult(
    val pngBytes: ByteArray,
    val metricsJson: String?,
    val jniRoundTripMs: Double,
)

/**
 * In-process Triton Inference Server wrapper backed by JavaCPP JNI bindings and the custom
 * `libtriton_metal.so` backend on Apple Silicon.
 */
@Suppress("TooManyFunctions") // Keep public callers intact while adding an internal pre-leased generation path.
class TritonMetalService(
    private val modelRepositoryPath: Path,
    private val backendDirectoryPath: Path,
    val modelName: String,
    private val weightInventory: ModelWeightInventory.Inventory = ModelWeightInventory.Inventory(0L, emptyMap()),
    private val onProgress: TritonLoadProgress? = null,
) : AutoCloseable {
    val repositoryPath: String
        get() = modelRepositoryPath.toAbsolutePath().normalize().toString()

    val totalWeightBytes: Long
        get() = weightInventory.totalBytes

    private val logger = LoggerFactory.getLogger(TritonMetalService::class.java)

    private val idleSeconds = readModelIdleSeconds()

    private val nativeLoadMs =
        run {
            report("provision", "Verifying native bundle and GPU compatibility…", TRITON_PERCENT_PROVISION)
            val started = System.nanoTime()
            NativeRuntime.load(NativeProvisioner.forBackends(backendDirectoryPath))
            tritonElapsedMs(started)
        }

    private val allocatedBuffers = ConcurrentHashMap<Long, BytePointer>()
    private val server: TRITONSERVER_Server
    private val allocator: TRITONSERVER_ResponseAllocator
    private val dispatcher = TritonRequestDispatcher()

    val jniLoaderMs: Double
    val tritonServerNewMs: Double

    private fun report(
        stage: String,
        message: String,
        percent: Int,
        bytesLoaded: Long? = null,
        etaMs: Long? = null,
    ) {
        onProgress?.onProgress(
            TritonLoadUpdate(
                stage = stage,
                message = message,
                percent = percent.coerceIn(TRITON_PERCENT_MIN, TRITON_PERCENT_MAX),
                totalBytes = weightInventory.totalBytes.takeIf { it > 0L },
                bytesLoaded = bytesLoaded,
                etaMs = etaMs,
            ),
        )
    }

    // Keep callback function pointers strongly referenced for the lifetime of the server
    private val allocFn =
        object : TRITONSERVER_ResponseAllocatorAllocFn_t() {
            override fun call(
                allocator: TRITONSERVER_ResponseAllocator?,
                tensorName: String?,
                byteSize: Long,
                memoryType: Int,
                memoryTypeId: Long,
                userp: Pointer?,
                buffer: PointerPointer<*>?,
                bufferUserp: PointerPointer<*>?,
                actualMemoryType: IntPointer?,
                actualMemoryTypeId: LongPointer?,
            ): TRITONSERVER_Error? {
                actualMemoryType?.put(0, TRITONSERVER_MEMORY_CPU)
                actualMemoryTypeId?.put(0, 0L)
                if (byteSize <= 0L) {
                    buffer?.put(0, null)
                    bufferUserp?.put(0, null)
                    return null
                }
                val ptr = BytePointer(byteSize)
                allocatedBuffers[ptr.address()] = ptr
                @Suppress("UNCHECKED_CAST")
                (buffer as? PointerPointer<Pointer>)?.put(0, ptr)
                @Suppress("UNCHECKED_CAST")
                (bufferUserp as? PointerPointer<Pointer>)?.put(0, ptr)
                return null
            }
        }

    private val releaseFn =
        object : TRITONSERVER_ResponseAllocatorReleaseFn_t() {
            override fun call(
                allocator: TRITONSERVER_ResponseAllocator?,
                buffer: Pointer?,
                bufferUserp: Pointer?,
                byteSize: Long,
                memoryType: Int,
                memoryTypeId: Long,
            ): TRITONSERVER_Error? {
                val addr = bufferUserp?.address() ?: buffer?.address() ?: 0L
                if (addr != 0L) {
                    allocatedBuffers.remove(addr)?.deallocate()
                }
                return null
            }
        }

    val apiVersion: String

    /**
     * True when the model's backend batches overlapping requests itself, so callers may hold
     * shared generation leases. Other backends serialize generation and need exclusive leases.
     */
    val concurrentGeneration: Boolean get() = primaryModel.concurrentGeneration
    private val models: TritonModels
    internal val primaryModel: TritonModel

    /** Output contracts declared by the loaded Triton model, used to select startup warmups. */
    val supportsEmbeddings: Boolean get() = primaryModel.supportsEmbeddings
    val supportsChatGeneration: Boolean get() = primaryModel.supportsChatGeneration
    internal val supportsRerank: Boolean get() = primaryModel.supportsRerank
    internal val supportsImages: Boolean get() = primaryModel.supportsImages

    init {
        report("jni", "Loading native Triton bindings…", TRITON_PERCENT_JNI)
        jniLoaderMs = nativeLoadMs

        val major = IntPointer(1)
        val minor = IntPointer(1)
        checkTriton(TRITONSERVER_ApiVersion(major, minor), "TRITONSERVER_ApiVersion")
        apiVersion = "${major.get(0)}.${minor.get(0)}"
        report("options", "Configuring Triton for `$modelName`…", TRITON_PERCENT_OPTIONS)

        val serverNewStarted = System.nanoTime()
        val options = TRITONSERVER_ServerOptions()
        checkTriton(TRITONSERVER_ServerOptionsNew(options), "ServerOptionsNew")
        try {
            checkTriton(
                TRITONSERVER_ServerOptionsSetModelRepositoryPath(
                    options,
                    modelRepositoryPath.toAbsolutePath().toString(),
                ),
                "SetModelRepositoryPath",
            )
            checkTriton(
                TRITONSERVER_ServerOptionsSetBackendDirectory(
                    options,
                    backendDirectoryPath.toAbsolutePath().toString(),
                ),
                "SetBackendDirectory",
            )
            checkTriton(TRITONSERVER_ServerOptionsSetModelControlMode(options, TRITONSERVER_MODEL_CONTROL_EXPLICIT), "SetModelControlMode")
            checkTriton(TRITONSERVER_ServerOptionsSetStartupModel(options, modelName), "SetStartupModel")
            // Report readiness for the serving primary model even if an auxiliary load failed.
            checkTriton(TRITONSERVER_ServerOptionsSetStrictReadiness(options, false), "SetStrictReadiness")
            checkTriton(TRITONSERVER_ServerOptionsSetLogInfo(options, true), "SetLogInfo")

            val loadingMsg =
                tritonSizeAnnotatedMessage(
                    "Loading `$modelName` weights into Metal",
                    weightInventory.totalBytes,
                )
            report("server", loadingMsg, TRITON_PERCENT_WEIGHTS_START, bytesLoaded = 0L)
            val srv = TRITONSERVER_Server()
            val tracker =
                TritonServerLoadTracker(
                    modelName = modelName,
                    inventory = weightInventory,
                    loadingMessage = loadingMsg,
                    onProgress = ::report,
                )
            tracker.start()
            try {
                checkTriton(TRITONSERVER_ServerNew(srv, options), "TRITONSERVER_ServerNew")
                server = srv
            } finally {
                tracker.stop()
            }
            report(
                "server",
                loadingMsg,
                TRITON_PERCENT_WEIGHTS_DONE,
                bytesLoaded = weightInventory.totalBytes.takeIf { it > 0L },
            )
        } finally {
            TRITONSERVER_ServerOptionsDelete(options)?.let { TRITONSERVER_ErrorDelete(it) }
        }
        tritonServerNewMs = tritonElapsedMs(serverNewStarted)

        report("model_ready", "Checking `$modelName` readiness…", TRITON_PERCENT_READINESS)
        val alloc = TRITONSERVER_ResponseAllocator()
        checkTriton(
            TRITONSERVER_ResponseAllocatorNew(alloc, allocFn, releaseFn, null),
            "TRITONSERVER_ResponseAllocatorNew",
        )
        allocator = alloc
        primaryModel = TritonModel(modelName, modelName, readModelConfig(server, modelName))
        models = TritonModels(server, modelRepositoryPath.toAbsolutePath().normalize(), primaryModel, ::verifyPrimaryArtifact)

        logger.info(
            "Started Triton Server (C API v{}, jniLoaderMs={}, serverNewMs={}) with modelRepository={} and backendDir={}",
            apiVersion,
            String.format(Locale.ROOT, "%.2f", jniLoaderMs),
            String.format(Locale.ROOT, "%.2f", tritonServerNewMs),
            modelRepositoryPath,
            backendDirectoryPath,
        )
        report("model_ready", "Model `$modelName` loaded; awaiting warmup…", TRITON_PERCENT_WARMUP)
    }

    private val leases = LeaseGate()

    private val idleMaintenance =
        idleSeconds.takeIf { it > 0 }?.let { seconds ->
            CoroutineScope(Dispatchers.IO).launch {
                while (isActive) {
                    delay(minOf(seconds, IDLE_CHECK_SECONDS).seconds)
                    leases.tryAcquire()?.use {
                        models.expireIdle(seconds.seconds.inWholeNanoseconds, dispatcher::hasPendingRequests)
                    }
                }
            }
        }

    /** Native requests submitted to Triton that have not been fully completed and released. */
    internal val pendingNativeRequests: Int get() = dispatcher.pendingRequests

    /**
     * Keeps this service open until the returned lease is closed, or returns null once closing
     * has begun. [close] waits for every lease, so in-flight work finishes before native teardown.
     */
    fun tryLease(): AutoCloseable? = leases.tryAcquire()

    internal fun tryGenerationLease(): LeaseGate.Lease? = leases.tryAcquire()

    /** Set once by the loader before this service is published for generation. */
    internal var primaryArtifact: ProvisionedModel? = null

    internal val primaryModelRef: String get() = primaryArtifact?.let { "$modelName@${it.version}" } ?: modelName

    private fun verifyPrimaryArtifact() {
        val artifact = primaryArtifact ?: return
        val entry = ModelCache(ModelCache.defaultRoot()).find(artifact.modelName, artifact.version)
        check(entry?.manifestHash == artifact.manifestHash && entry.repository == artifact.repository) {
            "Cached artifact `$primaryModelRef` is unavailable"
        }
    }

    internal suspend fun <T> withModel(
        ref: String,
        repository: Path,
        lease: LeaseGate.Lease,
        provision: (String, String?) -> ProvisionedModel?,
        infer: suspend (TritonModel) -> T,
    ): T =
        leases.infer(lease) {
            val sameRepository = repository.toAbsolutePath().normalize().toString() == repositoryPath
            val isPrimary = ref == primaryModelRef && (primaryArtifact != null || sameRepository)
            val target = if (isPrimary) models.acquirePrimary() else models.acquire(ref, repository, provision)
            try {
                infer(target)
            } finally {
                target.release()
            }
        }

    private suspend fun <T> withPrimaryModel(infer: suspend (LeasedModel) -> T): T =
        (leases.tryAcquire() ?: error(SERVICE_CLOSED)).use { lease ->
            withModel(primaryModelRef, modelRepositoryPath, lease, { _, _ -> null }) { target ->
                infer(LeasedModel(this, lease, target, primaryModelRef))
            }
        }

    fun status(): TritonMetalStatus =
        leases.withLease(SERVICE_CLOSED) {
            val srvReady = BooleanArray(1)
            checkTriton(TRITONSERVER_ServerIsReady(server, srvReady), "ServerIsReady")
            val mdlReady = BooleanArray(1)
            val err = TRITONSERVER_ServerModelIsReady(server, modelName, -1L, mdlReady)
            if (err != null) {
                TRITONSERVER_ErrorDelete(err)
                mdlReady[0] = false
            }
            TritonMetalStatus(
                apiVersion = apiVersion,
                serverReady = srvReady[0],
                modelName = modelName,
                modelReady = mdlReady[0],
                modelRepositoryPath = modelRepositoryPath.toAbsolutePath().toString(),
                backendDirectoryPath = backendDirectoryPath.toAbsolutePath().toString(),
                jniLoaderMs = jniLoaderMs,
                tritonServerNewMs = tritonServerNewMs,
            )
        }

    suspend fun generate(
        promptOrChatMl: String,
        maxTokens: Int = TRITON_DEFAULT_MAX_TOKENS,
        temperature: Float = 0.0f,
    ): String = generateWithMetrics(promptOrChatMl, maxTokens, temperature, includeMetrics = false).reply

    suspend fun generateWithMetrics(
        promptOrChatMl: String,
        maxTokens: Int = TRITON_DEFAULT_MAX_TOKENS,
        temperature: Float = 0.0f,
        includeMetrics: Boolean = true,
    ): TritonGenerationResult = generateWithMetricsUnderLease(promptOrChatMl, maxTokens, temperature, includeMetrics, null)

    internal suspend fun generateWithMetricsUnderLease(
        promptOrChatMl: String,
        maxTokens: Int?,
        temperature: Float,
        includeMetrics: Boolean,
        selected: LeasedModel?,
    ): TritonGenerationResult {
        if (selected == null) {
            return withPrimaryModel { generateWithMetricsUnderLease(promptOrChatMl, maxTokens, temperature, includeMetrics, it) }
        }
        return leases.infer(selected.lease) {
            val target = selected.model
            check(target.supportsChatGeneration) { "Model `${target.ref}` does not provide REPLY output" }
            val limit = maxTokens ?: TRITON_DEFAULT_MAX_TOKENS.takeUnless { target.automaticMaxTokens }
            val outputs =
                dispatcher.infer(server, allocator, target.nativeName, "", TRITON_GENERATE_TIMEOUT_SECONDS) { request ->
                    addString(request, "PROMPT", promptOrChatMl)
                    limit?.let { addInt32(request, "MAX_TOKENS", it) }
                    addFp32(request, "TEMPERATURE", temperature)
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddRequestedOutput(request, "REPLY"),
                        "AddRequestedOutput(REPLY)",
                    )
                    if (includeMetrics) {
                        checkTriton(
                            TRITONSERVER_InferenceRequestAddRequestedOutput(request, "METRICS"),
                            "AddRequestedOutput(METRICS)",
                        )
                    }
                }
            TritonGenerationResult(
                reply = outputs.text("REPLY") ?: "",
                metricsJson = outputs.text("METRICS"),
                jniRoundTripMs = outputs.roundTripMs,
            )
        }
    }

    suspend fun embed(texts: List<String>): List<FloatArray> = embedWithMetrics(texts).embeddings

    suspend fun embedWithMetrics(texts: List<String>): TritonEmbedResult = withPrimaryModel { embedWithMetrics(texts, it.model, it.lease) }

    internal suspend fun embedWithMetrics(
        texts: List<String>,
        target: TritonModel,
        lease: LeaseGate.Lease?,
    ): TritonEmbedResult =
        leases.infer(lease) {
            check(target.supportsEmbeddings) { "Model `${target.ref}` does not provide EMBEDDING output" }
            require(texts.isNotEmpty()) { "embed texts must not be empty" }
            val embeddings = ArrayList<FloatArray>(texts.size)
            var totalMs = 0.0
            for (text in texts) {
                val started = System.nanoTime()
                val outputs =
                    dispatcher.infer(server, allocator, target.nativeName, "(embed)", TRITON_GENERATE_TIMEOUT_SECONDS) { request ->
                        addString(request, target.embeddingInput, text, label = "${target.embeddingInput}/embed")
                        checkTriton(
                            TRITONSERVER_InferenceRequestAddRequestedOutput(request, "EMBEDDING"),
                            "AddRequestedOutput(EMBEDDING)",
                        )
                    }
                embeddings += outputs.floats("EMBEDDING") ?: error("EMBEDDING output missing from Metal response")
                totalMs += tritonElapsedMs(started)
            }
            TritonEmbedResult(embeddings = embeddings, jniRoundTripMs = totalMs)
        }

    internal suspend fun score(prompts: List<String>): List<Float> =
        withPrimaryModel { scoreWithMetrics(prompts, it.model, it.lease).scores }

    internal suspend fun scoreWithMetrics(
        prompts: List<String>,
        target: TritonModel,
        lease: LeaseGate.Lease?,
    ): TritonScoreResult =
        leases.infer(lease) {
            check(target.supportsRerank) { "Model `${target.ref}` does not provide SCORE output" }
            require(prompts.isNotEmpty()) { "score prompts must not be empty" }
            val scores = ArrayList<Float>(prompts.size)
            var totalMs = 0.0
            for (prompt in prompts) {
                val started = System.nanoTime()
                val outputs =
                    dispatcher.infer(server, allocator, target.nativeName, "(score)", TRITON_GENERATE_TIMEOUT_SECONDS) { request ->
                        addString(request, "PROMPT", prompt, label = "PROMPT/score")
                        checkTriton(
                            TRITONSERVER_InferenceRequestAddRequestedOutput(request, "SCORE"),
                            "AddRequestedOutput(SCORE)",
                        )
                    }
                scores += outputs.score()
                totalMs += tritonElapsedMs(started)
            }
            TritonScoreResult(scores = scores, jniRoundTripMs = totalMs)
        }

    // The image inputs mirror the backend's IMAGE tensor contract and the OpenAI-compatible
    // call sites; grouping them into one parameter object would change this published API.
    @Suppress("LongParameterList")
    suspend fun generateImage(
        prompt: String,
        width: Int = TRITON_DEFAULT_IMAGE_SIZE,
        height: Int = TRITON_DEFAULT_IMAGE_SIZE,
        steps: Int = TRITON_DEFAULT_IMAGE_STEPS,
        seed: Long = 0L,
        inferModelName: String? = null,
    ): ByteArray = generateImageWithMetrics(prompt, width, height, steps, seed, inferModelName).pngBytes

    // Preserve the published image API and its backend tensor inputs rather than introduce a parameter object.
    @Suppress("LongParameterList")
    suspend fun generateImageWithMetrics(
        prompt: String,
        width: Int = TRITON_DEFAULT_IMAGE_SIZE,
        height: Int = TRITON_DEFAULT_IMAGE_SIZE,
        steps: Int = TRITON_DEFAULT_IMAGE_STEPS,
        seed: Long = 0L,
        inferModelName: String? = null,
    ): TritonImageResult =
        (leases.tryAcquire() ?: error(SERVICE_CLOSED)).use { lease ->
            val ref = inferModelName?.takeIf { it.isNotBlank() } ?: primaryModelRef
            withModel(ref, modelRepositoryPath, lease, { _, _ -> null }) { target ->
                generateImageWithMetrics(OpenAiImageGeneration(prompt, width, height, steps, seed, ref), target, lease)
            }
        }

    internal suspend fun generateImageWithMetrics(
        input: OpenAiImageGeneration,
        target: TritonModel,
        lease: LeaseGate.Lease?,
    ): TritonImageResult =
        leases.infer(lease) {
            check(target.supportsImages) { "Model `${target.ref}` does not provide IMAGE output" }
            val outputs =
                dispatcher.infer(server, allocator, target.nativeName, "(image)", TRITON_IMAGE_TIMEOUT_SECONDS) { request ->
                    addString(request, "PROMPT", input.prompt, label = "PROMPT/image")
                    addInt32(request, "WIDTH", input.width)
                    addInt32(request, "HEIGHT", input.height)
                    addInt32(request, "STEPS", input.steps)
                    addInt64(request, "SEED", input.seed)
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddRequestedOutput(request, "IMAGE"),
                        "AddRequestedOutput(IMAGE)",
                    )
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddRequestedOutput(request, "METRICS"),
                        "AddRequestedOutput(METRICS/image)",
                    )
                }
            TritonImageResult(
                pngBytes = outputs.bytes("IMAGE") ?: error("IMAGE output missing — load a task=image Metal model"),
                metricsJson = outputs.text("METRICS"),
                jniRoundTripMs = outputs.roundTripMs,
            )
        }

    override fun close() {
        idleMaintenance?.cancel()
        if (!leases.closeAndAwait()) return
        TRITONSERVER_ServerDelete(server)?.let { TRITONSERVER_ErrorDelete(it) }
        TRITONSERVER_ResponseAllocatorDelete(allocator)?.let { TRITONSERVER_ErrorDelete(it) }
        // Callbacks stay alive until the server, which may still invoke them, is gone.
        allocFn.close()
        releaseFn.close()
        dispatcher.close()
    }

    companion object {
        private val logger = LoggerFactory.getLogger(TritonMetalService::class.java)

        fun tryCreateFromEnvironment(
            explicitModelRepo: String? = System.getenv("TRITON_MODEL_REPOSITORY"),
            explicitBackendDir: String? = System.getenv("TRITON_BACKEND_DIR"),
            modelName: String? = System.getenv("TRITON_MODEL_NAME"),
            onProgress: TritonLoadProgress? = null,
        ): TritonMetalService? {
            val selection =
                selectTritonModel(explicitModelRepo, modelName) { stage, message, percent, totalBytes ->
                    onProgress?.onProgress(
                        TritonLoadUpdate(
                            stage = stage,
                            message = message,
                            percent = percent,
                            totalBytes = totalBytes,
                        ),
                    )
                } ?: return null
            return start(selection, explicitBackendDir, onProgress)
        }

        // A failed local start is a reported fallback to other backends, so every native failure
        // mode - including linkage errors - has to be caught here.
        @Suppress("TooGenericExceptionCaught")
        private fun start(
            selection: TritonModelSelection,
            explicitBackendDir: String?,
            onProgress: TritonLoadProgress?,
        ): TritonMetalService? =
            try {
                onProgress?.onProgress(
                    TritonLoadUpdate(
                        stage = "provision",
                        message = "Verifying native bundle and GPU compatibility…",
                        percent = TRITON_PERCENT_PROVISION,
                        totalBytes = selection.inventory.totalBytes.takeIf { it > 0L },
                    ),
                )
                val installation = NativeProvisioner.shared(explicitBackendDir, retry = true)
                TritonMetalService(
                    modelRepositoryPath = selection.repository,
                    backendDirectoryPath = installation.backends,
                    modelName = selection.modelName,
                    weightInventory = selection.inventory,
                    onProgress = onProgress,
                )
            } catch (t: Throwable) {
                logger.warn("Failed starting local Triton Metal service: {}", t.message, t)
                onProgress?.onProgress(
                    TritonLoadUpdate(
                        stage = "failed",
                        message = t.message ?: "Metal load failed",
                        percent = TRITON_PERCENT_MIN,
                        totalBytes = selection.inventory.totalBytes.takeIf { it > 0L },
                    ),
                )
                null
            }
    }
}

private fun readModelIdleSeconds(): Long {
    val configured = System.getenv("K_INFER_MODEL_IDLE_SECONDS") ?: return DEFAULT_MODEL_IDLE_SECONDS
    return requireNotNull(configured.toLongOrNull()?.takeIf { it >= 0 }) {
        "K_INFER_MODEL_IDLE_SECONDS must be a nonnegative integer"
    }
}

/** Runs [operation] on the IO dispatcher under a lease that keeps the service open. */
internal suspend fun <T> LeaseGate.infer(
    lease: LeaseGate.Lease? = null,
    operation: suspend () -> T,
): T =
    withContext(Dispatchers.IO) {
        if (lease == null) {
            withLease(SERVICE_CLOSED) { operation() }
        } else {
            lease.requireOwner(this@infer)
            operation()
        }
    }

private val modelConfigJson = Json { ignoreUnknownKeys = true }

private const val LIBLLAMA_BACKEND = "libllama"

internal fun readModelConfig(
    server: TRITONSERVER_Server,
    modelName: String,
): JsonObject? {
    val message = TRITONSERVER_Message()
    TRITONSERVER_ServerModelConfig(server, modelName, -1L, 1, message)?.let {
        TRITONSERVER_ErrorDelete(it)
        return null
    }
    try {
        return readableModelConfig {
            val base = BytePointer()
            val size = SizeTPointer(1)
            checkTriton(TRITONSERVER_MessageSerializeToJson(message, base, size), "MessageSerializeToJson")
            ByteArray(size.get(0).toInt()).also { base.limit(size.get(0)).get(it) }.decodeToString()
        }
    } finally {
        TRITONSERVER_MessageDelete(message)?.let { TRITONSERVER_ErrorDelete(it) }
    }
}

internal fun readableModelConfig(read: () -> String): JsonObject? =
    try {
        modelConfigJson.parseToJsonElement(read()) as? JsonObject
    } catch (_: IllegalStateException) {
        null
    } catch (_: IllegalArgumentException) {
        null
    }

internal fun modelOutputNames(config: JsonObject?): Set<String>? =
    try {
        config?.let {
            val outputs = it["output"]?.jsonArray
            outputs?.mapNotNull { output -> output.jsonObject["name"]?.jsonPrimitive?.content }?.toSet() ?: emptySet()
        }
    } catch (_: IllegalStateException) {
        null
    } catch (_: IllegalArgumentException) {
        null
    }

internal fun schedulesConcurrently(config: JsonObject?): Boolean = modelBackend(config) == LIBLLAMA_BACKEND

internal fun allowsAutomaticMaxTokens(config: JsonObject?): Boolean =
    modelBackend(config) == LIBLLAMA_BACKEND &&
        (config?.get("input") as? JsonArray).orEmpty().any { value ->
            val input = value as? JsonObject ?: return@any false
            (input["name"] as? JsonPrimitive)?.content == "MAX_TOKENS" &&
                (input["optional"] as? JsonPrimitive)?.booleanOrNull == true
        }

private fun modelBackend(config: JsonObject?): String? = (config?.get("backend") as? JsonPrimitive)?.content
