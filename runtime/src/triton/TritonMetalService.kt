package org.gsio.kkt.runtime

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.IntPointer
import org.bytedeco.javacpp.LongPointer
import org.bytedeco.javacpp.Pointer
import org.bytedeco.javacpp.PointerPointer
import org.bytedeco.javacpp.SizeTPointer
import org.bytedeco.tritonserver.global.tritonserver.*
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Error
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceRequest
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceRequestReleaseFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceResponse
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceResponseCompleteFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocator
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocatorAllocFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocatorReleaseFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Server
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ServerOptions
import org.slf4j.LoggerFactory
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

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
            report("provision", "Verifying native bundle and GPU compatibility…", 8)
            val started = System.nanoTime()
            NativeRuntime.load(NativeProvisioner.forBackends(backendDirectoryPath))
            (System.nanoTime() - started) / 1_000_000.0
        }

    private val allocatedBuffers = ConcurrentHashMap<Long, BytePointer>()
    private val server: TRITONSERVER_Server
    private val allocator: TRITONSERVER_ResponseAllocator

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
                percent = percent.coerceIn(0, 100),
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
        report("jni", "Loading native Triton bindings…", 12)
        jniLoaderMs = nativeLoadMs

        val major = IntPointer(1)
        val minor = IntPointer(1)
        checkTriton(TRITONSERVER_ApiVersion(major, minor), "TRITONSERVER_ApiVersion")
        apiVersion = "${major.get(0)}.${minor.get(0)}"
        report("options", "Configuring Triton for `$modelName`…", 22)

        val tSrv0 = System.nanoTime()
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

            val sizeLabel =
                if (weightInventory.totalBytes > 0L) {
                    ModelWeightInventory.formatBytes(weightInventory.totalBytes)
                } else {
                    null
                }
            val loadingMsg =
                buildString {
                    append("Loading `$modelName` weights into Metal")
                    if (sizeLabel != null) append(" ($sizeLabel)")
                    append("…")
                }
            report("server", loadingMsg, 28, bytesLoaded = 0L)
            val srv = TRITONSERVER_Server()
            val tracker =
                ServerLoadTracker(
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
                90,
                bytesLoaded = weightInventory.totalBytes.takeIf { it > 0L },
            )
        } finally {
            TRITONSERVER_ServerOptionsDelete(options)?.let { TRITONSERVER_ErrorDelete(it) }
        }
        tritonServerNewMs = (System.nanoTime() - tSrv0) / 1_000_000.0

        report("model_ready", "Checking `$modelName` readiness…", 92)
        val alloc = TRITONSERVER_ResponseAllocator()
        checkTriton(
            TRITONSERVER_ResponseAllocatorNew(alloc, allocFn, releaseFn, null),
            "TRITONSERVER_ResponseAllocatorNew",
        )
        allocator = alloc

        logger.info(
            "Started Triton Server (C API v{}, jniLoaderMs={}, serverNewMs={}) with modelRepository={} and backendDir={}",
            apiVersion,
            String.format("%.2f", jniLoaderMs),
            String.format("%.2f", tritonServerNewMs),
            modelRepositoryPath,
            backendDirectoryPath,
        )
        report("model_ready", "Model `$modelName` loaded; awaiting warmup…", 93)
    }

    fun status(): TritonMetalStatus {
        val srvReady = BooleanArray(1)
        checkTriton(TRITONSERVER_ServerIsReady(server, srvReady), "ServerIsReady")
        val mdlReady = BooleanArray(1)
        val err = TRITONSERVER_ServerModelIsReady(server, modelName, -1L, mdlReady)
        if (err != null) {
            TRITONSERVER_ErrorDelete(err)
            mdlReady[0] = false
        }
        return TritonMetalStatus(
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
        maxTokens: Int = 96,
        temperature: Float = 0.0f,
    ): String = generateWithMetrics(promptOrChatMl, maxTokens, temperature, includeMetrics = false).reply

    suspend fun embed(texts: List<String>): List<FloatArray> = embedWithMetrics(texts).embeddings

    suspend fun embedWithMetrics(texts: List<String>): TritonEmbedResult =
        withContext(Dispatchers.IO) {
            require(texts.isNotEmpty()) { "embed texts must not be empty" }
            val out = ArrayList<FloatArray>(texts.size)
            var totalMs = 0.0
            for (text in texts) {
                val t0 = System.nanoTime()
                val request = TRITONSERVER_InferenceRequest()
                checkTriton(
                    TRITONSERVER_InferenceRequestNew(request, server, modelName, -1L),
                    "InferenceRequestNew(embed)",
                )
                checkTriton(
                    TRITONSERVER_InferenceRequestSetReleaseCallback(request, requestReleaseFn, null),
                    "SetReleaseCallback(embed)",
                )

                val utf8 = text.toByteArray(StandardCharsets.UTF_8)
                val packed =
                    ByteBuffer.allocate(4 + utf8.size).order(ByteOrder.LITTLE_ENDIAN).apply {
                        putInt(utf8.size)
                        put(utf8)
                        flip()
                    }
                val inputPtr = BytePointer(packed.remaining().toLong())
                inputPtr.asByteBuffer().put(packed)
                val shape = longArrayOf(1L)

                try {
                    // Use PROMPT so existing chat model configs accept the request; backend
                    // Embed path also accepts INPUT when task=embed declares it.
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddInput(request, "PROMPT", TRITONSERVER_TYPE_BYTES, shape, 1L),
                        "AddInput(PROMPT/embed)",
                    )
                    checkTriton(
                        TRITONSERVER_InferenceRequestAppendInputData(
                            request,
                            "PROMPT",
                            inputPtr,
                            (4 + utf8.size).toLong(),
                            TRITONSERVER_MEMORY_CPU,
                            0L,
                        ),
                        "AppendInputData(PROMPT/embed)",
                    )
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddRequestedOutput(request, "EMBEDDING"),
                        "AddRequestedOutput(EMBEDDING)",
                    )

                    val responseFuture = CompletableFuture<TRITONSERVER_InferenceResponse>()
                    val completeFn =
                        object : TRITONSERVER_InferenceResponseCompleteFn_t() {
                            override fun call(
                                response: TRITONSERVER_InferenceResponse?,
                                flags: Int,
                                userp: Pointer?,
                            ) {
                                if (response != null) {
                                    responseFuture.complete(response)
                                } else if (!responseFuture.isDone) {
                                    responseFuture.completeExceptionally(
                                        IllegalStateException("Triton embed completed with null response"),
                                    )
                                }
                            }
                        }
                    try {
                        checkTriton(
                            TRITONSERVER_InferenceRequestSetResponseCallback(
                                request,
                                allocator,
                                null,
                                completeFn,
                                null,
                            ),
                            "SetResponseCallback(embed)",
                        )
                        checkTriton(TRITONSERVER_ServerInferAsync(server, request, null), "ServerInferAsync(embed)")
                        val response = responseFuture.get(180, TimeUnit.SECONDS)
                        try {
                            checkTriton(TRITONSERVER_InferenceResponseError(response), "InferenceResponseError(embed)")
                            val vec =
                                readFp32Output(response, "EMBEDDING")
                                    ?: error("EMBEDDING output missing from Metal response")
                            out += vec
                        } finally {
                            TRITONSERVER_InferenceResponseDelete(response)?.let { TRITONSERVER_ErrorDelete(it) }
                            completeFn.close()
                        }
                    } finally {
                        // request released by callback
                    }
                } finally {
                    inputPtr.deallocate()
                }
                totalMs += (System.nanoTime() - t0) / 1_000_000.0
            }
            TritonEmbedResult(embeddings = out, jniRoundTripMs = totalMs)
        }

    suspend fun generateImage(
        prompt: String,
        width: Int = 512,
        height: Int = 512,
        steps: Int = 4,
        seed: Long = 0L,
        inferModelName: String? = null,
    ): ByteArray = generateImageWithMetrics(prompt, width, height, steps, seed, inferModelName).pngBytes

    suspend fun generateImageWithMetrics(
        prompt: String,
        width: Int = 512,
        height: Int = 512,
        steps: Int = 4,
        seed: Long = 0L,
        inferModelName: String? = null,
    ): TritonImageResult =
        withContext(Dispatchers.IO) {
            val targetModel = inferModelName?.takeIf { it.isNotBlank() } ?: modelName
            val t0 = System.nanoTime()
            val request = TRITONSERVER_InferenceRequest()
            checkTriton(
                TRITONSERVER_InferenceRequestNew(request, server, targetModel, -1L),
                "InferenceRequestNew(image)",
            )
            checkTriton(
                TRITONSERVER_InferenceRequestSetReleaseCallback(request, requestReleaseFn, null),
                "SetReleaseCallback(image)",
            )

            val utf8 = prompt.toByteArray(StandardCharsets.UTF_8)
            val packedPrompt =
                ByteBuffer.allocate(4 + utf8.size).order(ByteOrder.LITTLE_ENDIAN).apply {
                    putInt(utf8.size)
                    put(utf8)
                    flip()
                }
            val promptPtr = BytePointer(packedPrompt.remaining().toLong())
            promptPtr.asByteBuffer().put(packedPrompt)

            fun intPtr(v: Int): BytePointer {
                val buf =
                    ByteBuffer
                        .allocate(4)
                        .order(ByteOrder.LITTLE_ENDIAN)
                        .putInt(v)
                        .apply { flip() }
                return BytePointer(4L).apply { asByteBuffer().put(buf) }
            }

            fun longPtr(v: Long): BytePointer {
                val buf =
                    ByteBuffer
                        .allocate(8)
                        .order(ByteOrder.LITTLE_ENDIAN)
                        .putLong(v)
                        .apply { flip() }
                return BytePointer(8L).apply { asByteBuffer().put(buf) }
            }
            val widthPtr = intPtr(width)
            val heightPtr = intPtr(height)
            val stepsPtr = intPtr(steps)
            val seedPtr = longPtr(seed)
            val shape = longArrayOf(1L)

            try {
                checkTriton(
                    TRITONSERVER_InferenceRequestAddInput(request, "PROMPT", TRITONSERVER_TYPE_BYTES, shape, 1L),
                    "AddInput(PROMPT/image)",
                )
                checkTriton(
                    TRITONSERVER_InferenceRequestAppendInputData(
                        request,
                        "PROMPT",
                        promptPtr,
                        (4 + utf8.size).toLong(),
                        TRITONSERVER_MEMORY_CPU,
                        0L,
                    ),
                    "AppendInputData(PROMPT/image)",
                )

                fun addInt(
                    name: String,
                    ptr: BytePointer,
                ) {
                    checkTriton(
                        TRITONSERVER_InferenceRequestAddInput(request, name, TRITONSERVER_TYPE_INT32, shape, 1L),
                        "AddInput($name)",
                    )
                    checkTriton(
                        TRITONSERVER_InferenceRequestAppendInputData(
                            request,
                            name,
                            ptr,
                            4L,
                            TRITONSERVER_MEMORY_CPU,
                            0L,
                        ),
                        "AppendInputData($name)",
                    )
                }
                addInt("WIDTH", widthPtr)
                addInt("HEIGHT", heightPtr)
                addInt("STEPS", stepsPtr)
                checkTriton(
                    TRITONSERVER_InferenceRequestAddInput(request, "SEED", TRITONSERVER_TYPE_INT64, shape, 1L),
                    "AddInput(SEED)",
                )
                checkTriton(
                    TRITONSERVER_InferenceRequestAppendInputData(
                        request,
                        "SEED",
                        seedPtr,
                        8L,
                        TRITONSERVER_MEMORY_CPU,
                        0L,
                    ),
                    "AppendInputData(SEED)",
                )
                checkTriton(
                    TRITONSERVER_InferenceRequestAddRequestedOutput(request, "IMAGE"),
                    "AddRequestedOutput(IMAGE)",
                )
                checkTriton(
                    TRITONSERVER_InferenceRequestAddRequestedOutput(request, "METRICS"),
                    "AddRequestedOutput(METRICS/image)",
                )

                val responseFuture = CompletableFuture<TRITONSERVER_InferenceResponse>()
                val completeFn =
                    object : TRITONSERVER_InferenceResponseCompleteFn_t() {
                        override fun call(
                            response: TRITONSERVER_InferenceResponse?,
                            flags: Int,
                            userp: Pointer?,
                        ) {
                            if (response != null) {
                                responseFuture.complete(response)
                            } else if (!responseFuture.isDone) {
                                responseFuture.completeExceptionally(
                                    IllegalStateException("Triton image completed with null response"),
                                )
                            }
                        }
                    }
                try {
                    checkTriton(
                        TRITONSERVER_InferenceRequestSetResponseCallback(
                            request,
                            allocator,
                            null,
                            completeFn,
                            null,
                        ),
                        "SetResponseCallback(image)",
                    )
                    checkTriton(TRITONSERVER_ServerInferAsync(server, request, null), "ServerInferAsync(image)")
                    val response = responseFuture.get(300, TimeUnit.SECONDS)
                    val roundTripMs = (System.nanoTime() - t0) / 1_000_000.0
                    try {
                        checkTriton(TRITONSERVER_InferenceResponseError(response), "InferenceResponseError(image)")
                        val png =
                            readBytesOutput(response, "IMAGE")
                                ?: error("IMAGE output missing — load a task=image Metal model")
                        val metrics = readBytesOutput(response, "METRICS")?.toString(StandardCharsets.UTF_8)
                        TritonImageResult(pngBytes = png, metricsJson = metrics, jniRoundTripMs = roundTripMs)
                    } finally {
                        TRITONSERVER_InferenceResponseDelete(response)?.let { TRITONSERVER_ErrorDelete(it) }
                        completeFn.close()
                    }
                } finally {
                    // request released by callback
                }
            } finally {
                promptPtr.deallocate()
                widthPtr.deallocate()
                heightPtr.deallocate()
                stepsPtr.deallocate()
                seedPtr.deallocate()
            }
        }

    private fun readFp32Output(
        response: TRITONSERVER_InferenceResponse,
        target: String,
    ): FloatArray? {
        val outCountPtr = IntPointer(1)
        checkTriton(TRITONSERVER_InferenceResponseOutputCount(response, outCountPtr), "OutputCount")
        val outCount = outCountPtr.get(0)
        for (idx in 0 until outCount) {
            val outName = BytePointer()
            val outDtype = IntPointer(1)
            val outShape = LongPointer()
            val outDims = LongPointer(1)
            val outBase = Pointer()
            val outByteSize = SizeTPointer(1)
            val outMemType = IntPointer(1)
            val outMemId = LongPointer(1)
            val outUserp = Pointer()
            checkTriton(
                TRITONSERVER_InferenceResponseOutput(
                    response,
                    idx,
                    outName,
                    outDtype,
                    outShape,
                    outDims,
                    outBase,
                    outByteSize,
                    outMemType,
                    outMemId,
                    outUserp,
                ),
                "InferenceResponseOutput($idx)",
            )
            val name = outName.string ?: ""
            if (name != target) continue
            val totalBytes = outByteSize.get(0).toInt()
            if (totalBytes < 4 || outBase.isNull) return FloatArray(0)
            val floats = totalBytes / 4
            val arr = FloatArray(floats)
            val bb = BytePointer(outBase).limit(totalBytes.toLong()).asByteBuffer().order(ByteOrder.LITTLE_ENDIAN)
            bb.asFloatBuffer().get(arr)
            return arr
        }
        return null
    }

    private fun readBytesOutput(
        response: TRITONSERVER_InferenceResponse,
        target: String,
    ): ByteArray? {
        val outCountPtr = IntPointer(1)
        checkTriton(TRITONSERVER_InferenceResponseOutputCount(response, outCountPtr), "OutputCount")
        val outCount = outCountPtr.get(0)
        for (idx in 0 until outCount) {
            val outName = BytePointer()
            val outDtype = IntPointer(1)
            val outShape = LongPointer()
            val outDims = LongPointer(1)
            val outBase = Pointer()
            val outByteSize = SizeTPointer(1)
            val outMemType = IntPointer(1)
            val outMemId = LongPointer(1)
            val outUserp = Pointer()
            checkTriton(
                TRITONSERVER_InferenceResponseOutput(
                    response,
                    idx,
                    outName,
                    outDtype,
                    outShape,
                    outDims,
                    outBase,
                    outByteSize,
                    outMemType,
                    outMemId,
                    outUserp,
                ),
                "InferenceResponseOutput($idx)",
            )
            val name = outName.string ?: ""
            if (name != target) continue
            val totalBytes = outByteSize.get(0).toInt()
            if (totalBytes < 4 || outBase.isNull) return ByteArray(0)
            val rawBytes = ByteArray(totalBytes)
            BytePointer(outBase).limit(totalBytes.toLong()).get(rawBytes)
            val strLen =
                ByteBuffer
                    .wrap(rawBytes, 0, 4)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .int
                    .coerceIn(0, totalBytes - 4)
            return rawBytes.copyOfRange(4, 4 + strLen)
        }
        return null
    }

    suspend fun generateWithMetrics(
        promptOrChatMl: String,
        maxTokens: Int = 96,
        temperature: Float = 0.0f,
        includeMetrics: Boolean = true,
    ): TritonGenerationResult =
        withContext(Dispatchers.IO) {
            val t0 = System.nanoTime()
            val request = TRITONSERVER_InferenceRequest()
            checkTriton(
                TRITONSERVER_InferenceRequestNew(request, server, modelName, -1L),
                "InferenceRequestNew",
            )
            checkTriton(
                TRITONSERVER_InferenceRequestSetReleaseCallback(request, requestReleaseFn, null),
                "SetReleaseCallback",
            )

            // Encode Triton TYPE_BYTES tensor: [uint32_le byteLength][UTF-8 bytes]
            val utf8 = promptOrChatMl.toByteArray(StandardCharsets.UTF_8)
            val packedPrompt =
                ByteBuffer.allocate(4 + utf8.size).order(ByteOrder.LITTLE_ENDIAN).apply {
                    putInt(utf8.size)
                    put(utf8)
                    flip()
                }
            val promptPtr = BytePointer(packedPrompt.remaining().toLong())
            promptPtr.asByteBuffer().put(packedPrompt)

            val maxTokBuf =
                ByteBuffer
                    .allocate(4)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(maxTokens)
                    .apply { flip() }
            val maxTokPtr = BytePointer(4L).apply { asByteBuffer().put(maxTokBuf) }

            val tempBuf =
                ByteBuffer
                    .allocate(4)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .putFloat(temperature)
                    .apply { flip() }
            val tempPtr = BytePointer(4L).apply { asByteBuffer().put(tempBuf) }

            val shape = longArrayOf(1L)
            checkTriton(
                TRITONSERVER_InferenceRequestAddInput(request, "PROMPT", TRITONSERVER_TYPE_BYTES, shape, 1L),
                "AddInput(PROMPT)",
            )
            checkTriton(
                TRITONSERVER_InferenceRequestAppendInputData(
                    request,
                    "PROMPT",
                    promptPtr,
                    (4 + utf8.size).toLong(),
                    TRITONSERVER_MEMORY_CPU,
                    0L,
                ),
                "AppendInputData(PROMPT)",
            )

            checkTriton(
                TRITONSERVER_InferenceRequestAddInput(request, "MAX_TOKENS", TRITONSERVER_TYPE_INT32, shape, 1L),
                "AddInput(MAX_TOKENS)",
            )
            checkTriton(
                TRITONSERVER_InferenceRequestAppendInputData(
                    request,
                    "MAX_TOKENS",
                    maxTokPtr,
                    4L,
                    TRITONSERVER_MEMORY_CPU,
                    0L,
                ),
                "AppendInputData(MAX_TOKENS)",
            )

            checkTriton(
                TRITONSERVER_InferenceRequestAddInput(request, "TEMPERATURE", TRITONSERVER_TYPE_FP32, shape, 1L),
                "AddInput(TEMPERATURE)",
            )
            checkTriton(
                TRITONSERVER_InferenceRequestAppendInputData(
                    request,
                    "TEMPERATURE",
                    tempPtr,
                    4L,
                    TRITONSERVER_MEMORY_CPU,
                    0L,
                ),
                "AppendInputData(TEMPERATURE)",
            )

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

            val responseFuture = CompletableFuture<TRITONSERVER_InferenceResponse>()
            val completeFn =
                object : TRITONSERVER_InferenceResponseCompleteFn_t() {
                    override fun call(
                        response: TRITONSERVER_InferenceResponse?,
                        flags: Int,
                        userp: Pointer?,
                    ) {
                        if (response != null) {
                            responseFuture.complete(response)
                        } else if (!responseFuture.isDone) {
                            responseFuture.completeExceptionally(
                                IllegalStateException("Triton completed inference with null response"),
                            )
                        }
                    }
                }

            try {
                checkTriton(
                    TRITONSERVER_InferenceRequestSetResponseCallback(
                        request,
                        allocator,
                        null,
                        completeFn,
                        null,
                    ),
                    "SetResponseCallback",
                )
                checkTriton(TRITONSERVER_ServerInferAsync(server, request, null), "ServerInferAsync")

                val response = responseFuture.get(180, TimeUnit.SECONDS)
                val roundTripMs = (System.nanoTime() - t0) / 1_000_000.0
                try {
                    checkTriton(TRITONSERVER_InferenceResponseError(response), "InferenceResponseError")

                    val outCountPtr = IntPointer(1)
                    checkTriton(
                        TRITONSERVER_InferenceResponseOutputCount(response, outCountPtr),
                        "InferenceResponseOutputCount",
                    )
                    val outCount = outCountPtr.get(0)
                    var replyText = ""
                    var metricsJson: String? = null

                    for (idx in 0 until outCount) {
                        val outName = BytePointer()
                        val outDtype = IntPointer(1)
                        val outShape = LongPointer()
                        val outDims = LongPointer(1)
                        val outBase = Pointer()
                        val outByteSize = SizeTPointer(1)
                        val outMemType = IntPointer(1)
                        val outMemId = LongPointer(1)
                        val outUserp = Pointer()

                        checkTriton(
                            TRITONSERVER_InferenceResponseOutput(
                                response,
                                idx,
                                outName,
                                outDtype,
                                outShape,
                                outDims,
                                outBase,
                                outByteSize,
                                outMemType,
                                outMemId,
                                outUserp,
                            ),
                            "InferenceResponseOutput($idx)",
                        )

                        val name = outName.string ?: ""
                        val totalBytes = outByteSize.get(0).toInt()
                        val decoded =
                            if (totalBytes >= 4 && !outBase.isNull) {
                                val rawBytes = ByteArray(totalBytes)
                                BytePointer(outBase).limit(totalBytes.toLong()).get(rawBytes)
                                val strLen =
                                    ByteBuffer
                                        .wrap(rawBytes, 0, 4)
                                        .order(ByteOrder.LITTLE_ENDIAN)
                                        .int
                                        .coerceIn(0, totalBytes - 4)
                                String(rawBytes, 4, strLen, StandardCharsets.UTF_8)
                            } else {
                                ""
                            }

                        when (name) {
                            "REPLY" -> replyText = decoded
                            "METRICS" -> metricsJson = decoded
                        }
                    }

                    TritonGenerationResult(
                        reply = replyText,
                        metricsJson = metricsJson,
                        jniRoundTripMs = roundTripMs,
                    )
                } finally {
                    TRITONSERVER_InferenceResponseDelete(response)?.let { TRITONSERVER_ErrorDelete(it) }
                    completeFn.close()
                }
            } finally {
                promptPtr.deallocate()
                maxTokPtr.deallocate()
                tempPtr.deallocate()
            }
        }

    override fun close() {
        TRITONSERVER_ResponseAllocatorDelete(allocator)?.let { TRITONSERVER_ErrorDelete(it) }
        TRITONSERVER_ServerDelete(server)?.let { TRITONSERVER_ErrorDelete(it) }
        allocFn.close()
        releaseFn.close()
        requestReleaseFn.close()
    }

    private fun checkTriton(
        err: TRITONSERVER_Error?,
        op: String,
    ) {
        if (err != null && !err.isNull) {
            val msg = TRITONSERVER_ErrorMessage(err) ?: "unknown error"
            val code = TRITONSERVER_ErrorCodeString(err) ?: "ERROR"
            TRITONSERVER_ErrorDelete(err)
            throw IllegalStateException("Triton $op failed [$code]: $msg")
        }
    }

    companion object {
        fun tryCreateFromEnvironment(
            explicitModelRepo: String? = System.getenv("TRITON_MODEL_REPOSITORY"),
            explicitBackendDir: String? = System.getenv("TRITON_BACKEND_DIR"),
            modelName: String? = System.getenv("TRITON_MODEL_NAME"),
            onProgress: TritonLoadProgress? = null,
        ): TritonMetalService? {
            val logger = LoggerFactory.getLogger(TritonMetalService::class.java)

            fun report(
                stage: String,
                message: String,
                percent: Int,
                totalBytes: Long? = null,
            ) {
                onProgress?.onProgress(
                    TritonLoadUpdate(
                        stage = stage,
                        message = message,
                        percent = percent,
                        totalBytes = totalBytes,
                    ),
                )
            }

            report("resolve", "Resolving model repository…", 4)
            val repoCandidates =
                listOfNotNull(
                    explicitModelRepo?.takeIf { it.isNotBlank() }?.let { Path.of(it) },
                    Path.of("models"),
                    Path.of("../models"),
                    Path.of(System.getProperty("user.dir"), "models"),
                ).map { it.toAbsolutePath().normalize() }

            val modelRepo =
                repoCandidates.firstOrNull { Files.isDirectory(it) } ?: run {
                    report("resolve", "No model repository found.", 4)
                    return null
                }
            val resolvedName =
                modelName?.takeIf { it.isNotBlank() }
                    ?: Files.list(modelRepo).use { stream ->
                        stream
                            .filter {
                                Files.isDirectory(it) && Files.isRegularFile(it.resolve("config.pbtxt"))
                            }.map { it.fileName.toString() }
                            .sorted()
                            .findFirst()
                            .orElse(null)
                    }
                    ?: run {
                        report("resolve", "No Triton model (config.pbtxt) found in repository.", 6)
                        return null
                    }

            if (!Files.isDirectory(modelRepo.resolve(resolvedName))) {
                report("resolve", "Model directory `$resolvedName` missing.", 6)
                return null
            }

            val inventory = ModelWeightInventory.scan(modelRepo, resolvedName)
            val sizeLabel = inventory.totalBytes.takeIf { it > 0L }?.let(ModelWeightInventory::formatBytes)
            report(
                "resolve",
                buildString {
                    append("Found `$resolvedName`")
                    if (sizeLabel != null) append(" ($sizeLabel)")
                    append("…")
                },
                7,
                totalBytes = inventory.totalBytes.takeIf { it > 0L },
            )

            report("resolve", "Locating local Triton backend for `$resolvedName`…", 8, inventory.totalBytes.takeIf { it > 0L })
            return try {
                report("provision", "Verifying native bundle and GPU compatibility…", 8)
                val installation = NativeProvisioner.shared(explicitBackendDir, retry = true)
                TritonMetalService(
                    modelRepositoryPath = modelRepo,
                    backendDirectoryPath = installation.backends,
                    modelName = resolvedName,
                    weightInventory = inventory,
                    onProgress = onProgress,
                )
            } catch (t: Throwable) {
                logger.warn("Failed starting local Triton Metal service: {}", t.message, t)
                onProgress?.onProgress(
                    TritonLoadUpdate(
                        stage = "failed",
                        message = t.message ?: "Metal load failed",
                        percent = 0,
                        totalBytes = inventory.totalBytes.takeIf { it > 0L },
                    ),
                )
                null
            }
        }
    }
}

/**
 * During [TRITONSERVER_ServerNew], tee stdout/stderr for weight-file mentions and
 * keep a slow residual percent creep so the UI never looks frozen.
 */
private class ServerLoadTracker(
    private val modelName: String,
    private val inventory: ModelWeightInventory.Inventory,
    private val loadingMessage: String,
    private val onProgress: (stage: String, message: String, percent: Int, bytesLoaded: Long?, etaMs: Long?) -> Unit,
) {
    private val done =
        java.util.concurrent.atomic
            .AtomicBoolean(false)
    private val matched = ConcurrentHashMap.newKeySet<String>()
    private val loadedBytes =
        java.util.concurrent.atomic
            .AtomicLong(0L)
    private val lastPercent =
        java.util.concurrent.atomic
            .AtomicInteger(28)
    private val startedAt = System.nanoTime()
    private var outTee: TeeStream? = null
    private var errTee: TeeStream? = null
    private var previousOut: java.io.PrintStream? = null
    private var previousErr: java.io.PrintStream? = null
    private var residualThread: Thread? = null

    fun start() {
        previousOut = System.out
        previousErr = System.err
        outTee = TeeStream(previousOut!!) { onLogLine(it) }
        errTee = TeeStream(previousErr!!) { onLogLine(it) }
        System.setOut(java.io.PrintStream(outTee, true))
        System.setErr(java.io.PrintStream(errTee, true))

        residualThread =
            Thread({
                while (!done.get()) {
                    try {
                        Thread.sleep(900)
                    } catch (_: InterruptedException) {
                        break
                    }
                    if (done.get()) break
                    // Only creep when logs have not advanced percent recently.
                    val current = lastPercent.get()
                    if (current in 28 until 85) {
                        val next = (current + 1).coerceAtMost(85)
                        if (lastPercent.compareAndSet(current, next)) {
                            publish(next, loadedBytes.get())
                        }
                    }
                }
            }, "triton-load-residual").apply {
                isDaemon = true
                start()
            }
    }

    fun stop() {
        done.set(true)
        residualThread?.interrupt()
        runCatching { residualThread?.join(500) }
        previousOut?.let { System.setOut(it) }
        previousErr?.let { System.setErr(it) }
        outTee?.closeTee()
        errTee?.closeTee()
    }

    private fun onLogLine(line: String) {
        if (line.isBlank()) return
        val lower = line.lowercase()
        var advanced = false
        for ((name, size) in inventory.files) {
            if (name in matched) continue
            if (line.contains(name) || lower.contains(name.lowercase())) {
                matched.add(name)
                val loaded = loadedBytes.addAndGet(size)
                advanced = true
                val pct = percentForBytes(loaded)
                lastPercent.updateAndGet { maxOf(it, pct) }
                publish(lastPercent.get(), loaded, detail = name)
            }
        }
        if (!advanced) {
            when {
                "tokenizer" in lower -> bumpTo(45, "tokenizer")
                "backend" in lower && "metal" in lower -> bumpTo(40, "Metal backend")
                "backend" in lower && "cuda" in lower -> bumpTo(40, "CUDA backend")
                "successfully loaded" in lower || "model load" in lower -> bumpTo(80, null)
                modelName.lowercase() in lower && ("load" in lower || "model" in lower) -> bumpTo(50, null)
            }
        }
    }

    private fun bumpTo(
        target: Int,
        detail: String?,
    ) {
        val next = lastPercent.updateAndGet { maxOf(it, target.coerceAtMost(88)) }
        publish(next, loadedBytes.get(), detail)
    }

    private fun percentForBytes(loaded: Long): Int {
        val total = inventory.totalBytes
        if (total <= 0L) return lastPercent.get()
        val fraction = (loaded.toDouble() / total.toDouble()).coerceIn(0.0, 1.0)
        return (28 + (fraction * 60.0)).toInt().coerceIn(28, 88)
    }

    private fun publish(
        percent: Int,
        loaded: Long,
        detail: String? = null,
    ) {
        val total = inventory.totalBytes.takeIf { it > 0L }
        val eta =
            if (total != null && loaded > 0L && loaded < total) {
                val elapsedMs = ((System.nanoTime() - startedAt) / 1_000_000L).coerceAtLeast(1L)
                val rate = loaded.toDouble() / elapsedMs
                if (rate > 0.0) ((total - loaded) / rate).toLong() else null
            } else {
                null
            }
        val msg =
            buildString {
                append(loadingMessage)
                if (detail != null) append("\n").append(detail)
                if (total != null) {
                    append("\n")
                    append(ModelWeightInventory.formatBytes(loaded))
                    append(" / ")
                    append(ModelWeightInventory.formatBytes(total))
                }
            }
        onProgress("server", msg, percent, loaded.takeIf { total != null }, eta)
    }

    private class TeeStream(
        private val downstream: java.io.PrintStream,
        private val onLine: (String) -> Unit,
    ) : java.io.OutputStream() {
        private val buffer = StringBuilder()

        override fun write(b: Int) {
            downstream.write(b)
            handle(b.toChar())
        }

        override fun write(
            b: ByteArray,
            off: Int,
            len: Int,
        ) {
            downstream.write(b, off, len)
            for (i in off until off + len) {
                handle((b[i].toInt() and 0xFF).toChar())
            }
        }

        private fun handle(ch: Char) {
            if (ch == '\n') {
                val line = buffer.toString()
                buffer.setLength(0)
                onLine(line)
            } else if (ch != '\r') {
                buffer.append(ch)
                if (buffer.length > 8_000) {
                    val line = buffer.toString()
                    buffer.setLength(0)
                    onLine(line)
                }
            }
        }

        fun closeTee() {
            if (buffer.isNotEmpty()) {
                onLine(buffer.toString())
                buffer.setLength(0)
            }
        }
    }
}
