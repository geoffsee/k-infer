package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.future.await
import kotlinx.coroutines.withTimeout
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.IntPointer
import org.bytedeco.javacpp.LongPointer
import org.bytedeco.javacpp.Pointer
import org.bytedeco.javacpp.SizeTPointer
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ErrorCodeString
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ErrorDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ErrorMessage
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestAddInput
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestAppendInputData
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestCancel
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestSetReleaseCallback
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestSetResponseCallback
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseError
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseOutput
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseOutputCount
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_MEMORY_CPU
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_REQUEST_RELEASE_ALL
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_RESPONSE_COMPLETE_FINAL
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerInferAsync
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_TYPE_BYTES
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_TYPE_FP32
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_TYPE_INT32
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_TYPE_INT64
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Error
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceRequest
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceRequestReleaseFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceResponse
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_InferenceResponseCompleteFn_t
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_ResponseAllocator
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Server
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicLong
import kotlin.time.Duration.Companion.seconds

internal fun checkTriton(
    err: TRITONSERVER_Error?,
    op: String,
    ownsError: Boolean = true,
) {
    if (err != null && !err.isNull) {
        val msg = TRITONSERVER_ErrorMessage(err) ?: "unknown error"
        val code = TRITONSERVER_ErrorCodeString(err) ?: "ERROR"
        if (ownsError) TRITONSERVER_ErrorDelete(err)
        error("Triton $op failed [$code]: $msg")
    }
}

/**
 * Native input buffers of a single inference request. Triton reads the appended data while the
 * request is in flight, so the buffers are released only once the response has been collected.
 */
internal class TritonRequestInputs : AutoCloseable {
    private val buffers = ArrayList<BytePointer>()

    fun addString(
        request: TRITONSERVER_InferenceRequest,
        name: String,
        value: String,
        label: String = name,
    ) = add(request, name, label, TRITONSERVER_TYPE_BYTES, packStringTensor(value))

    fun addInt32(
        request: TRITONSERVER_InferenceRequest,
        name: String,
        value: Int,
        label: String = name,
    ) = add(request, name, label, TRITONSERVER_TYPE_INT32, packInt32Tensor(value))

    fun addInt64(
        request: TRITONSERVER_InferenceRequest,
        name: String,
        value: Long,
        label: String = name,
    ) = add(request, name, label, TRITONSERVER_TYPE_INT64, packInt64Tensor(value))

    fun addFp32(
        request: TRITONSERVER_InferenceRequest,
        name: String,
        value: Float,
        label: String = name,
    ) = add(request, name, label, TRITONSERVER_TYPE_FP32, packFp32Tensor(value))

    private fun add(
        request: TRITONSERVER_InferenceRequest,
        name: String,
        label: String,
        dataType: Int,
        payload: ByteArray,
    ) {
        val pointer = BytePointer(payload.size.toLong())
        buffers.add(pointer)
        pointer.asByteBuffer().put(payload)
        checkTriton(
            TRITONSERVER_InferenceRequestAddInput(request, name, dataType, longArrayOf(1L), 1L),
            "AddInput($label)",
        )
        checkTriton(
            TRITONSERVER_InferenceRequestAppendInputData(
                request,
                name,
                pointer,
                payload.size.toLong(),
                TRITONSERVER_MEMORY_CPU,
                0L,
            ),
            "AppendInputData($label)",
        )
    }

    override fun close() = buffers.forEach { it.deallocate() }
}

/** Raw response tensors of one completed inference, keyed by output name. */
internal class TritonOutputs(
    private val raw: Map<String, ByteArray>,
    val roundTripMs: Double,
) {
    fun bytes(name: String): ByteArray? = raw[name]?.let(::decodeBytesTensor)

    fun text(name: String): String? = raw[name]?.let(::decodeStringTensor)

    fun floats(name: String): FloatArray? = raw[name]?.let(::decodeFp32Tensor)
}

/**
 * Routes the responses and releases of every in-flight request through one shared pair of native
 * callbacks, keyed by a per-request native token. JavaCPP caps live callback instances per
 * function-pointer class, so per-request callbacks would limit concurrency.
 *
 * A request's input buffers stay allocated until Triton releases the request, even when the
 * caller stops waiting first; a response that arrives after its caller gave up is deleted here.
 */
internal class TritonRequestDispatcher : AutoCloseable {
    private class InFlight(
        val token: BytePointer,
        val inputs: TritonRequestInputs,
    ) {
        val response = CompletableFuture<TRITONSERVER_InferenceResponse>()
        var request: TRITONSERVER_InferenceRequest? = null
        var released = false
        var finalResponse = false
    }

    private val inFlight = ConcurrentHashMap<Long, InFlight>()
    private val submittedCount = AtomicLong()
    private val finalResponseCount = AtomicLong()
    private val releaseCount = AtomicLong()
    private val duplicateFinalCount = AtomicLong()

    /** Requests submitted to Triton whose final response or release has not arrived yet. */
    val pendingRequests: Int get() = inFlight.size

    /** Diagnostic counters: submissions, final callbacks, releases, duplicate final callbacks. */
    val lifecycleCounts: LongArray
        get() = longArrayOf(submittedCount.get(), finalResponseCount.get(), releaseCount.get(), duplicateFinalCount.get())

    private val responseFn =
        object : TRITONSERVER_InferenceResponseCompleteFn_t() {
            override fun call(
                response: TRITONSERVER_InferenceResponse?,
                flags: Int,
                userp: Pointer?,
            ) {
                val entry = userp?.address()?.let(inFlight::get)
                if ((flags and TRITONSERVER_RESPONSE_COMPLETE_FINAL) != 0) {
                    finalResponseCount.incrementAndGet()
                    if (entry == null || synchronized(entry) { entry.finalResponse }) duplicateFinalCount.incrementAndGet()
                }
                if (response != null && (entry == null || !entry.response.complete(response))) {
                    deleteResponse(response)
                }
                if (entry != null && (flags and TRITONSERVER_RESPONSE_COMPLETE_FINAL) != 0) {
                    entry.response.completeExceptionally(IllegalStateException("Triton inference completed with null response"))
                    finish(entry) { finalResponse = true }
                }
            }
        }

    private val releaseFn =
        object : TRITONSERVER_InferenceRequestReleaseFn_t() {
            override fun call(
                request: TRITONSERVER_InferenceRequest?,
                flags: Int,
                userp: Pointer?,
            ) {
                if ((flags and TRITONSERVER_REQUEST_RELEASE_ALL) == 0) return
                releaseCount.incrementAndGet()
                val entry = userp?.address()?.let(inFlight::get)
                if (entry == null) {
                    request?.let { TRITONSERVER_InferenceRequestDelete(it)?.let(::TRITONSERVER_ErrorDelete) }
                    return
                }
                finish(entry) {
                    released = true
                    request?.let { TRITONSERVER_InferenceRequestDelete(it)?.let(::TRITONSERVER_ErrorDelete) }
                    inputs.close()
                }
            }
        }

    private inline fun finish(
        entry: InFlight,
        update: InFlight.() -> Unit,
    ) {
        val done =
            synchronized(entry) {
                entry.update()
                entry.released && entry.finalResponse
            }
        if (done && inFlight.remove(entry.token.address(), entry)) entry.token.deallocate()
    }

    /**
     * Submits one request, waits for its single response, and copies the outputs before deleting
     * it. Cancelling the caller or exceeding [timeoutSeconds] cancels the request inside Triton.
     */
    @Suppress("LongParameterList")
    suspend fun infer(
        server: TRITONSERVER_Server,
        allocator: TRITONSERVER_ResponseAllocator,
        modelName: String,
        label: String,
        timeoutSeconds: Long,
        build: TritonRequestInputs.(TRITONSERVER_InferenceRequest) -> Unit,
    ): TritonOutputs {
        val started = System.nanoTime()
        val entry = submit(server, allocator, modelName, label, build)
        val response = await(entry, label, timeoutSeconds)
        val roundTripMs = tritonElapsedMs(started)
        try {
            // The response owns this error until InferenceResponseDelete.
            checkTriton(TRITONSERVER_InferenceResponseError(response), "InferenceResponseError$label", ownsError = false)
            return TritonOutputs(readOutputs(response), roundTripMs)
        } finally {
            deleteResponse(response)
        }
    }

    private fun submit(
        server: TRITONSERVER_Server,
        allocator: TRITONSERVER_ResponseAllocator,
        modelName: String,
        label: String,
        build: TritonRequestInputs.(TRITONSERVER_InferenceRequest) -> Unit,
    ): InFlight {
        val entry = InFlight(BytePointer(1L), TritonRequestInputs())
        inFlight[entry.token.address()] = entry
        var submitted = false
        try {
            val request = TRITONSERVER_InferenceRequest()
            checkTriton(TRITONSERVER_InferenceRequestNew(request, server, modelName, -1L), "InferenceRequestNew$label")
            synchronized(entry) { entry.request = request }
            checkTriton(
                TRITONSERVER_InferenceRequestSetReleaseCallback(request, releaseFn, entry.token),
                "SetReleaseCallback$label",
            )
            checkTriton(
                TRITONSERVER_InferenceRequestSetResponseCallback(request, allocator, null, responseFn, entry.token),
                "SetResponseCallback$label",
            )
            entry.inputs.build(request)
            checkTriton(TRITONSERVER_ServerInferAsync(server, request, null), "ServerInferAsync$label")
            submittedCount.incrementAndGet()
            submitted = true
        } finally {
            if (!submitted) {
                // Triton never took ownership, so neither callback will run for this request.
                inFlight.remove(entry.token.address())
                entry.request?.let { TRITONSERVER_InferenceRequestDelete(it)?.let(::TRITONSERVER_ErrorDelete) }
                entry.inputs.close()
                entry.token.deallocate()
            }
        }
        return entry
    }

    private suspend fun await(
        entry: InFlight,
        label: String,
        timeoutSeconds: Long,
    ): TRITONSERVER_InferenceResponse =
        try {
            withTimeout(timeoutSeconds.seconds) { entry.response.await() }
        } catch (timeout: TimeoutCancellationException) {
            abandon(entry)
            throw TimeoutException("Triton inference$label timed out after ${timeoutSeconds}s").initCause(timeout)
        } catch (cancelled: CancellationException) {
            abandon(entry)
            throw cancelled
        }

    private fun abandon(entry: InFlight) {
        synchronized(entry) {
            if (!entry.released) {
                entry.request?.let { TRITONSERVER_InferenceRequestCancel(it)?.let(::TRITONSERVER_ErrorDelete) }
            }
        }
        // Whichever side completes the future first owns the response: the callback deletes a
        // response that arrives after this, and this deletes one that arrived just before.
        if (!entry.response.completeExceptionally(CancellationException("Caller stopped waiting"))) {
            entry.response.getNow(null)?.let(::deleteResponse)
        }
    }

    override fun close() {
        responseFn.close()
        releaseFn.close()
    }
}

private fun deleteResponse(response: TRITONSERVER_InferenceResponse) {
    TRITONSERVER_InferenceResponseDelete(response)?.let { TRITONSERVER_ErrorDelete(it) }
}

private fun readOutputs(response: TRITONSERVER_InferenceResponse): Map<String, ByteArray> {
    val outCountPtr = IntPointer(1)
    checkTriton(TRITONSERVER_InferenceResponseOutputCount(response, outCountPtr), "OutputCount")
    val outputs = LinkedHashMap<String, ByteArray>()
    for (idx in 0 until outCountPtr.get(0)) {
        val outName = BytePointer()
        val outBase = Pointer()
        val outByteSize = SizeTPointer(1)
        checkTriton(
            TRITONSERVER_InferenceResponseOutput(
                response,
                idx,
                outName,
                IntPointer(1),
                LongPointer(),
                LongPointer(1),
                outBase,
                outByteSize,
                IntPointer(1),
                LongPointer(1),
                Pointer(),
            ),
            "InferenceResponseOutput($idx)",
        )
        val totalBytes = outByteSize.get(0).toInt()
        val raw =
            if (totalBytes >= TRITON_BYTES_PREFIX_SIZE && !outBase.isNull) {
                ByteArray(totalBytes).also { BytePointer(outBase).limit(totalBytes.toLong()).get(it) }
            } else {
                ByteArray(0)
            }
        outputs[outName.string ?: ""] = raw
    }
    return outputs
}
