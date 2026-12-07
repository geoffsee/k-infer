package org.gsio.kkt.runtime

import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class TritonModelSelectionTest {
    @Test
    fun generationChecksVersionOfSelectedInstance() {
        assertTrue(matchesGenerationModel("model", "v1", "model@v1"))
        assertFalse(matchesGenerationModel("model", "v2", "model@v1"))
        assertFalse(matchesGenerationModel("model", null, "model@v1"))
        assertFalse(matchesGenerationModel("other", "v1", "model@v1"))
        assertTrue(matchesGenerationModel("model", "v2", "model"))
    }

    @Test
    fun unreadableConfigurationRetainsNonConcurrentFallback() {
        assertTrue(readableConcurrentConfig { """{"backend":"libllama"}""" })
        assertFalse(readableConcurrentConfig { """{"backend":"cuda"}""" })
        assertFalse(readableConcurrentConfig { "{}" })
        assertFalse(readableConcurrentConfig { "invalid json" })
        assertFalse(readableConcurrentConfig { "[]" })
        assertFalse(readableConcurrentConfig { error("native serialization failed") })
    }
}
