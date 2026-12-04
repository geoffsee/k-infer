package org.gsio.kkt.runtime

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class TritonTensorsTest {
    private fun littleEndian(bytes: ByteArray) = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

    @Test
    fun stringTensorIsLengthPrefixedUtf8() {
        val packed = packStringTensor("héllo")
        val utf8 = "héllo".toByteArray(Charsets.UTF_8)
        assertEquals(TRITON_BYTES_PREFIX_SIZE + utf8.size, packed.size)
        assertEquals(utf8.size, littleEndian(packed).int)
        assertContentEquals(utf8, packed.copyOfRange(TRITON_BYTES_PREFIX_SIZE, packed.size))
        assertEquals("héllo", decodeStringTensor(packed))
        assertContentEquals(utf8, decodeBytesTensor(packed))
    }

    @Test
    fun scalarTensorsUseLittleEndianFixedWidths() {
        assertContentEquals(byteArrayOf(1, 0, 0, 0), packInt32Tensor(1))
        assertContentEquals(byteArrayOf(2, 0, 0, 0, 0, 0, 0, 0), packInt64Tensor(2))
        assertEquals(-1, littleEndian(packInt32Tensor(-1)).int)
        assertEquals(Long.MAX_VALUE, littleEndian(packInt64Tensor(Long.MAX_VALUE)).long)
        assertEquals(TRITON_FP32_SIZE, packFp32Tensor(0.25f).size)
        assertEquals(0.25f, littleEndian(packFp32Tensor(0.25f)).float)
    }

    @Test
    fun bytesTensorDecodingClampsTheDeclaredLength() {
        // Trailing bytes after the declared element are ignored.
        assertEquals("ok", decodeStringTensor(packStringTensor("ok") + byteArrayOf(9, 9)))
        val overstated =
            ByteBuffer
                .allocate(TRITON_BYTES_PREFIX_SIZE + 2)
                .order(ByteOrder.LITTLE_ENDIAN)
                .putInt(99)
                .put("ab".toByteArray())
                .array()
        assertEquals("ab", decodeStringTensor(overstated))
        val negative =
            ByteBuffer
                .allocate(TRITON_BYTES_PREFIX_SIZE + 4)
                .order(ByteOrder.LITTLE_ENDIAN)
                .putInt(-5)
                .putInt(7)
                .array()
        assertContentEquals(ByteArray(0), decodeBytesTensor(negative))
    }

    @Test
    fun truncatedTensorsDecodeToEmptyValues() {
        assertContentEquals(ByteArray(0), decodeBytesTensor(ByteArray(0)))
        assertContentEquals(ByteArray(0), decodeBytesTensor(byteArrayOf(1, 2, 3)))
        assertEquals("", decodeStringTensor(byteArrayOf(1, 2, 3)))
        assertContentEquals(FloatArray(0), decodeFp32Tensor(byteArrayOf(1, 2, 3)))
        assertContentEquals(ByteArray(0), decodeBytesTensor(packStringTensor("")))
    }

    @Test
    fun fp32TensorDecodesEveryCompleteElement() {
        val raw =
            ByteBuffer
                .allocate(3 * TRITON_FP32_SIZE)
                .order(ByteOrder.LITTLE_ENDIAN)
                .putFloat(1.5f)
                .putFloat(-2.25f)
                .putFloat(0.0f)
                .array()
        assertContentEquals(floatArrayOf(1.5f, -2.25f, 0.0f), decodeFp32Tensor(raw))
        // A trailing partial element is dropped instead of failing the read.
        assertContentEquals(floatArrayOf(1.5f), decodeFp32Tensor(packFp32Tensor(1.5f) + byteArrayOf(7, 7)))
    }
}
