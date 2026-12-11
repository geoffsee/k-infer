package org.gsio.kkt.runtime

import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatMessage
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlin.test.fail

/** Serving contracts for model routing, token accounting, and truncation reporting. */
class ServingContractRegressionTest {
    @Test
    fun explicitEchoModelDoesNotReachTheConfiguredProvider() =
        runBlocking {
            val engine = MockEngine { fail("The reserved echo model must not call a provider") }
            val cloud = CloudLlmClient(HttpClient(engine) { install(ContentNegotiation) { json(Json) } })
            ChatService(
                RuntimeConfig("provider-key", null, PreferredBackend.OpenAI),
                cloud = cloud,
                startMetalAsync = false,
            ).use { chat ->
                assertEquals("openai", chat.backendMode())
                val response = chat.generateFromMessages(listOf("user" to "hello"), model = "echo")
                assertEquals("(echo) You said: hello", response.reply)
                assertEquals("echo", response.mode)
            }
        }

    @Test
    fun reportedCompletionTokensNeverExceedTheRequestedLimit() =
        runBlocking {
            echoChat().use { chat ->
                val request =
                    OpenAiChatCompletionRequest(
                        model = "echo",
                        maxTokens = 4,
                        messages = listOf(OpenAiChatMessage("user", "a user message far longer than four tokens worth of text")),
                    )
                val usage = assertNotNull(HybridOpenAiClient(chat).complete(request).usage)
                assertTrue(usage.completionTokens <= 4, "completion_tokens=${usage.completionTokens} exceeds max_tokens=4")
                assertEquals(usage.promptTokens + usage.completionTokens, usage.totalTokens)
            }
        }

    @Test
    fun nestedBackendMetricsCountEveryGeneratedToken() {
        val raw = """{"load":{"engine_total_ms":1},"inference":{"prompt_tokens":12,"generated_tokens":400,"ttft_ms":2.5}}"""
        val metrics = MetricsParser.fromMetalJson(raw, 4.0)
        assertEquals(400, metrics.generatedTokens)
        assertEquals(12, metrics.promptTokens)
        assertEquals(2.5, metrics.ttftMs)
        assertEquals(raw, metrics.rawJson)
    }

    @Test
    fun repliesStoppedByTheTokenLimitReportLength() {
        assertEquals("length", finishReasonFor(400, 400))
        assertEquals("stop", finishReasonFor(22, 400))
        assertEquals("stop", finishReasonFor(null, 400))
        assertEquals(22, completionTokensFor(22, "ignored", 400))
        assertEquals(400, completionTokensFor(null, "x".repeat(4000), 400))
    }

    @Test
    fun omittedChatLimitUsesTheRequestReservation() {
        val raw =
            """{"inference":{"prompt_tokens":512,"generated_tokens":246},"scheduler":{"reserved_tokens":1024}}"""
        val metrics = MetricsParser.fromMetalJson(raw, null)
        val budget = completionLimitFor(null, metrics)
        assertEquals(512, budget)
        assertEquals(246, completionTokensFor(metrics.generatedTokens, "ignored", budget))
        assertEquals("stop", finishReasonFor(metrics.generatedTokens, budget))
        assertEquals("length", finishReasonFor(budget, budget))
        assertEquals(32, completionLimitFor(32, metrics))
        assertEquals(DEFAULT_MAX_TOKENS, completionLimitFor(null, null))
    }
}
