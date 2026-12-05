package org.gsio.kkt.runtime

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
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestSetReleaseCallback
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceRequestSetResponseCallback
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseError
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseOutput
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_InferenceResponseOutputCount
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_MEMORY_CPU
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
import java.util.concurrent.TimeUnit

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

/** Request/response plumbing of one server and response allocator pair. */
internal class TritonCall(
    private val server: TRITONSERVER_Server,
    private val allocator: TRITONSERVER_ResponseAllocator,
    private val releaseFn: TRITONSERVER_InferenceRequestReleaseFn_t,
) {
    fun newRequest(
        modelName: String,
        label: String,
    ): TRITONSERVER_InferenceRequest {
        val request = TRITONSERVER_InferenceRequest()
        checkTriton(
            TRITONSERVER_InferenceRequestNew(request, server, modelName, -1L),
            "InferenceRequestNew$label",
        )
        checkTriton(
            TRITONSERVER_InferenceRequestSetReleaseCallback(request, releaseFn, null),
            "SetReleaseCallback$label",
        )
        return request
    }

    /**
     * Submits [request], waits for its single response and copies every output tensor out before
     * the response is deleted. The request itself is released by its release callback.
     */
    fun awaitOutputs(
        request: TRITONSERVER_InferenceRequest,
        label: String,
        timeoutSeconds: Long,
        startedAtNanos: Long,
    ): TritonOutputs {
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
                            IllegalStateException("Triton inference$label completed with null response"),
                        )
                    }
                }
            }
        checkTriton(
            TRITONSERVER_InferenceRequestSetResponseCallback(request, allocator, null, completeFn, null),
            "SetResponseCallback$label",
        )
        checkTriton(TRITONSERVER_ServerInferAsync(server, request, null), "ServerInferAsync$label")
        val response = responseFuture.get(timeoutSeconds, TimeUnit.SECONDS)
        val roundTripMs = tritonElapsedMs(startedAtNanos)
        try {
            // The response owns this error until InferenceResponseDelete.
            checkTriton(TRITONSERVER_InferenceResponseError(response), "InferenceResponseError$label", ownsError = false)
            return TritonOutputs(readOutputs(response), roundTripMs)
        } finally {
            TRITONSERVER_InferenceResponseDelete(response)?.let { TRITONSERVER_ErrorDelete(it) }
            completeFn.close()
        }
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
}
