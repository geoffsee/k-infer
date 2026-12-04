package org.gsio.kkt.runtime

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

/** Triton `TYPE_BYTES` tensors frame every element as `[uint32_le byteLength][payload]`. */
internal const val TRITON_BYTES_PREFIX_SIZE = 4

internal const val TRITON_INT32_SIZE = 4

internal const val TRITON_FP32_SIZE = 4

internal const val TRITON_INT64_SIZE = 8

internal fun packBytesTensor(payload: ByteArray): ByteArray =
    ByteBuffer
        .allocate(TRITON_BYTES_PREFIX_SIZE + payload.size)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putInt(payload.size)
        .put(payload)
        .array()

internal fun packStringTensor(value: String): ByteArray = packBytesTensor(value.toByteArray(StandardCharsets.UTF_8))

internal fun packInt32Tensor(value: Int): ByteArray =
    ByteBuffer
        .allocate(TRITON_INT32_SIZE)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putInt(value)
        .array()

internal fun packInt64Tensor(value: Long): ByteArray =
    ByteBuffer
        .allocate(TRITON_INT64_SIZE)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putLong(value)
        .array()

internal fun packFp32Tensor(value: Float): ByteArray =
    ByteBuffer
        .allocate(TRITON_FP32_SIZE)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putFloat(value)
        .array()

/** Length-prefixed payload of a single-element `TYPE_BYTES` tensor; empty when the element is truncated. */
internal fun decodeBytesTensor(raw: ByteArray): ByteArray {
    if (raw.size < TRITON_BYTES_PREFIX_SIZE) return ByteArray(0)
    val length =
        ByteBuffer
            .wrap(raw, 0, TRITON_BYTES_PREFIX_SIZE)
            .order(ByteOrder.LITTLE_ENDIAN)
            .int
            .coerceIn(0, raw.size - TRITON_BYTES_PREFIX_SIZE)
    return raw.copyOfRange(TRITON_BYTES_PREFIX_SIZE, TRITON_BYTES_PREFIX_SIZE + length)
}

internal fun decodeStringTensor(raw: ByteArray): String = decodeBytesTensor(raw).toString(StandardCharsets.UTF_8)

/** Raw `TYPE_FP32` tensor contents; unlike `TYPE_BYTES` these carry no length prefix. */
internal fun decodeFp32Tensor(raw: ByteArray): FloatArray {
    if (raw.size < TRITON_FP32_SIZE) return FloatArray(0)
    val values = FloatArray(raw.size / TRITON_FP32_SIZE)
    ByteBuffer
        .wrap(raw)
        .order(ByteOrder.LITTLE_ENDIAN)
        .asFloatBuffer()
        .get(values)
    return values
}
