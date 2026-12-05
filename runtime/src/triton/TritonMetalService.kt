package org.gsio.kkt.runtime

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.IntPointer
import org.bytedeco.javacpp.LongPointer
import org.bytedeco.javacpp.Pointer
import org.bytedeco.javacpp.PointerPointer
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ApiVersion
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ErrorDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestAddRequestedOutput
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_MEMORY_CPU
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_REQUEST_RELEASE_ALL
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ResponseAllocatorDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ResponseAllocatorNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerIsReady
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerModelIsReady
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetBackendDirectory
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetLogInfo
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerOptionsSetModelRepositoryPath
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Error
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceRequest
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceRequestReleaseFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocator
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocatorAllocFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocatorReleaseFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Server
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ServerOptions
import org.slf4j.LoggerFactory
import java.nio.file.Path
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

private const val TRITON_DEFAULT_MAX_TOKENS = 96

private const val TRITON_DEFAULT_IMAGE_SIZE = 512

private const val TRITON_DEFAULT_IMAGE_STEPS = 4

private const val TRITON_GENERATE_TIMEOUT_SECONDS = 180L

private const val TRITON_IMAGE_TIMEOUT_SECONDS = 300L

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

data class TritonImageResult(
    val pngBytes: ByteArray,
    val metricsJson: String?,
    val jniRoundTripMs: Double,
)

/**
 * In-process Triton Inference Server wrapper backed by JavaCPP JNI bindings and the custom
 * `libtriton_metal.so` backend on Apple Silicon.
 */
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
    private val calls: TritonCall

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

    private val requestReleaseFn =
        object : TRITONSERVER_InferenceRequestReleaseFn_t() {
            override fun call(
                request: TRITONSERVER_InferenceRequest?,
                flags: Int,
                userp: Pointer?,
            ) {
                if (request != null && (flags and TRITONSERVER_REQUEST_RELEASE_ALL) != 0) {
                    TRITONSERVER_InferenceRequestDelete(request)?.let { TRITONSERVER_ErrorDelete(it) }
                }
            }
        }

    val apiVersion: String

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
        calls = TritonCall(server, allocator, requestReleaseFn)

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

    private val lifetime = ReentrantReadWriteLock()
    private var closed = false

    private fun <T> withServer(operation: () -> T): T =
        lifetime.read {
            check(!closed) { "The selected Triton service has closed" }
            operation()
        }

    private suspend fun <T> infer(operation: () -> T): T = withContext(Dispatchers.IO) { withServer(operation) }

    fun status(): TritonMetalStatus =
        withServer {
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
    ): TritonGenerationResult =
        infer {
            val started = System.nanoTime()
            val request = calls.newRequest(modelName, "")
            val outputs =
                TritonRequestInputs().use { inputs ->
                    inputs.addString(request, "PROMPT", promptOrChatMl)
                    inputs.addInt32(request, "MAX_TOKENS", maxTokens)
                    inputs.addFp32(request, "TEMPERATURE", temperature)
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
                    calls.awaitOutputs(request, "", TRITON_GENERATE_TIMEOUT_SECONDS, started)
                }
            TritonGenerationResult(
                reply = outputs.text("REPLY") ?: "",
                metricsJson = outputs.text("METRICS"),
                jniRoundTripMs = outputs.roundTripMs,
            )
        }

    suspend fun embed(texts: List<String>): List<FloatArray> = embedWithMetrics(texts).embeddings

    suspend fun embedWithMetrics(texts: List<String>): TritonEmbedResult =
        infer {
            require(texts.isNotEmpty()) { "embed texts must not be empty" }
            val embeddings = ArrayList<FloatArray>(texts.size)
            var totalMs = 0.0
            for (text in texts) {
                val started = System.nanoTime()
                val request = calls.newRequest(modelName, "(embed)")
                val outputs =
                    TritonRequestInputs().use { inputs ->
                        // Use PROMPT so existing chat model configs accept the request; the backend
                        // Embed path also accepts INPUT when task=embed declares it.
                        inputs.addString(request, "PROMPT", text, label = "PROMPT/embed")
                        checkTriton(
                            TRITONSERVER_InferenceRequestAddRequestedOutput(request, "EMBEDDING"),
                            "AddRequestedOutput(EMBEDDING)",
                        )
                        calls.awaitOutputs(request, "(embed)", TRITON_GENERATE_TIMEOUT_SECONDS, started)
                    }
                embeddings += outputs.floats("EMBEDDING") ?: error("EMBEDDING output missing from Metal response")
                totalMs += tritonElapsedMs(started)
            }
            TritonEmbedResult(embeddings = embeddings, jniRoundTripMs = totalMs)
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
        infer {
            val targetModel = inferModelName?.takeIf { it.isNotBlank() } ?: modelName
            val started = System.nanoTime()
            val request = calls.newRequest(targetModel, "(image)")
            val outputs =
                TritonRequestInputs().use { inputs ->
                    inputs.addString(request, "PROMPT", prompt, label = "PROMPT/image")
                    inputs.addInt32(request, "WIDTH", width)
                    inputs.addInt32(request, "HEIGHT", height)
                    inputs.addInt32(request, "STEPS", steps)
                    inputs.addInt64(request, "SEED", seed)
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddRequestedOutput(request, "IMAGE"),
                        "AddRequestedOutput(IMAGE)",
                    )
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddRequestedOutput(request, "METRICS"),
                        "AddRequestedOutput(METRICS/image)",
                    )
                    calls.awaitOutputs(request, "(image)", TRITON_IMAGE_TIMEOUT_SECONDS, started)
                }
            TritonImageResult(
                pngBytes = outputs.bytes("IMAGE") ?: error("IMAGE output missing — load a task=image Metal model"),
                metricsJson = outputs.text("METRICS"),
                jniRoundTripMs = outputs.roundTripMs,
            )
        }

    override fun close() {
        lifetime.write {
            if (closed) return
            closed = true
            TRITONSERVER_ServerDelete(server)?.let { TRITONSERVER_ErrorDelete(it) }
            TRITONSERVER_ResponseAllocatorDelete(allocator)?.let { TRITONSERVER_ErrorDelete(it) }
            allocFn.close()
            releaseFn.close()
            requestReleaseFn.close()
        }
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
