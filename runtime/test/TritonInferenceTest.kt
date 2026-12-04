package org.gsio.kkt.runtime

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNull

class TritonInferenceTest {
    @Test
    fun anAbsentTritonErrorIsNotAFailure() {
        checkTriton(null, "TRITONSERVER_ApiVersion")
    }

    @Test
    fun closingAnEmptyInputSetReleasesNothing() {
        TritonRequestInputs().close()
    }

    @Test
    fun responseOutputsDecodePerNameAndTensorType() {
        val outputs =
            TritonOutputs(
                raw =
                    mapOf(
                        "REPLY" to packStringTensor("ready"),
                        "METRICS" to packStringTensor("{\"tokens\":3}"),
                        "EMBEDDING" to (packFp32Tensor(0.5f) + packFp32Tensor(-1.25f)),
                    ),
                roundTripMs = 12.5,
            )
        assertEquals("ready", outputs.text("REPLY"))
        assertEquals("{\"tokens\":3}", outputs.text("METRICS"))
        assertContentEquals("ready".toByteArray(), outputs.bytes("REPLY"))
        assertContentEquals(floatArrayOf(0.5f, -1.25f), outputs.floats("EMBEDDING"))
        assertEquals(12.5, outputs.roundTripMs)
        assertNull(outputs.text("IMAGE"), "a missing output is reported as absent, not as an empty value")
        assertNull(outputs.bytes("IMAGE"))
        assertNull(outputs.floats("IMAGE"))
    }
}
