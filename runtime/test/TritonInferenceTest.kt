package org.gsio.kkt.runtime

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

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
    fun modelOutputDetectionSelectsEmbeddingAndChatWarmups() {
        val outputs =
            modelOutputNames(
                readableModelConfig {
                    """{"output":[{"name":"EMBEDDING","data_type":"TYPE_FP32"},{"name":"REPLY","data_type":"TYPE_STRING"}]}"""
                },
            )
        assertEquals(setOf("EMBEDDING", "REPLY"), outputs)
        assertTrue("EMBEDDING" in outputs.orEmpty())
        assertTrue("REPLY" in outputs.orEmpty())
        assertFalse("REPLY" in modelOutputNames(readableModelConfig { """{"output":[{"name":"EMBEDDING"}]}""" }).orEmpty())
        assertNull(modelOutputNames(readableModelConfig { "not json" }))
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
