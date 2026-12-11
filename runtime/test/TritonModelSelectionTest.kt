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
        assertTrue(schedulesConcurrently(readableModelConfig { """{"backend":"libllama"}""" }))
        assertFalse(schedulesConcurrently(readableModelConfig { """{"backend":"cuda"}""" }))
        assertFalse(schedulesConcurrently(readableModelConfig { "{}" }))
        assertFalse(schedulesConcurrently(readableModelConfig { "invalid json" }))
        assertFalse(schedulesConcurrently(readableModelConfig { "[]" }))
        assertFalse(schedulesConcurrently(readableModelConfig { error("native serialization failed") }))
    }

    @Test
    fun onlyLibLlamaModelsWithAnOptionalLimitAllowAutomaticGenerationBudget() {
        val optional = """"input":[{"name":"MAX_TOKENS","optional":true}]"""
        assertTrue(allowsAutomaticMaxTokens(readableModelConfig { """{"backend":"libllama",$optional}""" }))
        assertFalse(allowsAutomaticMaxTokens(readableModelConfig { """{"backend":"cuda",$optional}""" }))
        assertFalse(
            allowsAutomaticMaxTokens(
                readableModelConfig { """{"backend":"libllama","input":[{"name":"MAX_TOKENS"}]}""" },
            ),
        )
        assertFalse(allowsAutomaticMaxTokens(readableModelConfig { """{"backend":"libllama","input":[]}""" }))
        assertFalse(allowsAutomaticMaxTokens(null))
    }
}
