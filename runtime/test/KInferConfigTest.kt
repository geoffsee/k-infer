package org.gsio.kkt.runtime

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class KInferConfigTest {
    @Test
    fun conversionPreservesExplicitRuntimeConfiguration() {
        val config = KInferConfig(PreferredBackend.Groq, "tiny", "/tmp/models", "open", "groq")
        val runtime = config.toRuntimeConfig()
        assertEquals(RuntimeConfig.State("open", "groq", PreferredBackend.Groq, "tiny", "/tmp/models"), runtime.snapshot())
        assertNull(runtime.modelStore)
    }

    @Test
    fun defaultsAndEnvironmentAreMappedConsistently() {
        val defaults = KInferConfig()
        assertEquals(PreferredBackend.Auto, defaults.backend)
        assertEquals("", defaults.modelName)
        // A developer's local model-store file can be invalid; fromEnv must surface that same failure.
        val store = runCatching { ModelStoreConfig.fromEnv() }
        val loaded = runCatching { KInferConfig.fromEnv() }
        if (store.isFailure) {
            assertEquals(store.exceptionOrNull()?.message, loaded.exceptionOrNull()?.message)
            return
        }
        val environment = loaded.getOrThrow()
        assertEquals(PreferredBackend.parse(System.getenv("K_INFER_BACKEND")), environment.backend)
        assertEquals(System.getenv("TRITON_MODEL_NAME").orEmpty(), environment.modelName)
        assertEquals(System.getenv("TRITON_MODEL_REPOSITORY"), environment.modelRepositoryPath)
        assertEquals(System.getenv("OPENAI_API_KEY"), environment.openAiApiKey)
        assertEquals(System.getenv("GROQ_API_KEY"), environment.groqApiKey)
        assertEquals(store.getOrNull(), environment.modelStore)
    }
}
