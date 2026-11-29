package org.gsio.kkt.server

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.IntPointer
import org.bytedeco.javacpp.Loader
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

/**
 * In-process Triton Inference Server wrapper backed by JavaCPP JNI bindings and the custom
 * `libtriton_metal.so` backend on Apple Silicon.
 */
class TritonMetalService(
    private val modelRepositoryPath: Path,
    private val backendDirectoryPath: Path,
    val modelName: String,
) : AutoCloseable {

    val repositoryPath: String
        get() = modelRepositoryPath.toAbsolutePath().normalize().toString()


    private val logger = LoggerFactory.getLogger(TritonMetalService::class.java)

    private val allocatedBuffers = ConcurrentHashMap<Long, BytePointer>()
    private val server: TRITONSERVER_Server
    private val allocator: TRITONSERVER_ResponseAllocator

    val jniLoaderMs: Double
    val tritonServerNewMs: Double

    // Keep callback function pointers strongly referenced for the lifetime of the server
    private val allocFn = object : TRITONSERVER_ResponseAllocatorAllocFn_t() {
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

    private val releaseFn = object : TRITONSERVER_ResponseAllocatorReleaseFn_t() {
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

    private val requestReleaseFn = object : TRITONSERVER_InferenceRequestReleaseFn_t() {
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
        val tJni0 = System.nanoTime()
        Loader.load(org.bytedeco.tritonserver.global.tritonserver::class.java)
        jniLoaderMs = (System.nanoTime() - tJni0) / 1_000_000.0

        val major = IntPointer(1)
        val minor = IntPointer(1)
        checkTriton(TRITONSERVER_ApiVersion(major, minor), "TRITONSERVER_ApiVersion")
        apiVersion = "${major.get(0)}.${minor.get(0)}"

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

            val srv = TRITONSERVER_Server()
            checkTriton(TRITONSERVER_ServerNew(srv, options), "TRITONSERVER_ServerNew")
            server = srv
        } finally {
            TRITONSERVER_ServerOptionsDelete(options)?.let { TRITONSERVER_ErrorDelete(it) }
        }
        tritonServerNewMs = (System.nanoTime() - tSrv0) / 1_000_000.0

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

    suspend fun generateWithMetrics(
        promptOrChatMl: String,
        maxTokens: Int = 96,
        temperature: Float = 0.0f,
        includeMetrics: Boolean = true,
    ): TritonGenerationResult = withContext(Dispatchers.IO) {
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
        val packedPrompt = ByteBuffer.allocate(4 + utf8.size).order(ByteOrder.LITTLE_ENDIAN).apply {
            putInt(utf8.size)
            put(utf8)
            flip()
        }
        val promptPtr = BytePointer(packedPrompt.remaining().toLong())
        promptPtr.asByteBuffer().put(packedPrompt)

        val maxTokBuf = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(maxTokens).apply { flip() }
        val maxTokPtr = BytePointer(4L).apply { asByteBuffer().put(maxTokBuf) }

        val tempBuf = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(temperature).apply { flip() }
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
        val completeFn = object : TRITONSERVER_InferenceResponseCompleteFn_t() {
            override fun call(
                response: TRITONSERVER_InferenceResponse?,
                flags: Int,
                userp: Pointer?,
            ) {
                if (response != null) {
                    responseFuture.complete(response)
                } else if (!responseFuture.isDone) {
                    responseFuture.completeExceptionally(
                        IllegalStateException("Triton completed inference with null response")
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
                    val decoded = if (totalBytes >= 4 && !outBase.isNull) {
                        val rawBytes = ByteArray(totalBytes)
                        BytePointer(outBase).limit(totalBytes.toLong()).get(rawBytes)
                        val strLen = ByteBuffer.wrap(rawBytes, 0, 4).order(ByteOrder.LITTLE_ENDIAN).int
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

    private fun checkTriton(err: TRITONSERVER_Error?, op: String) {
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
        ): TritonMetalService? {
            val logger = LoggerFactory.getLogger(TritonMetalService::class.java)

            val repoCandidates = listOfNotNull(
                explicitModelRepo?.takeIf { it.isNotBlank() }?.let { Path.of(it) },
                Path.of("models"),
                Path.of("../models"),
                Path.of(System.getProperty("user.dir"), "models"),
            ).map { it.toAbsolutePath().normalize() }

            val modelRepo = repoCandidates.firstOrNull { Files.isDirectory(it) } ?: return null
            val resolvedName = modelName?.takeIf { it.isNotBlank() }
                ?: Files.list(modelRepo).use { stream ->
                    stream.filter {
                        Files.isDirectory(it) && Files.isRegularFile(it.resolve("config.pbtxt"))
                    }.map { it.fileName.toString() }.sorted().findFirst().orElse(null)
                }
                ?: return null

            if (!Files.isDirectory(modelRepo.resolve(resolvedName))) return null

            val tritonHome = System.getenv("TRITON_HOME")?.takeIf { it.isNotBlank() }
                ?: "${System.getProperty("user.home")}/tritonserver"
            val backendCandidates = listOfNotNull(
                explicitBackendDir?.takeIf { it.isNotBlank() }?.let { Path.of(it) },
                Path.of(tritonHome, "backends"),
                Path.of("vendor/javacpp-presets/tritonserver/cppbuild/macosx-arm64/backends"),
                Path.of("../vendor/javacpp-presets/tritonserver/cppbuild/macosx-arm64/backends"),
            )
            val backendDir = backendCandidates.firstOrNull {
                Files.exists(it.resolve("metal/libtriton_metal.so"))
            } ?: return null

            return try {
                TritonMetalService(
                    modelRepositoryPath = modelRepo,
                    backendDirectoryPath = backendDir,
                    modelName = resolvedName,
                )
            } catch (t: Throwable) {
                logger.warn("Failed starting local Triton Metal service: {}", t.message, t)
                null
            }
        }
    }
}
