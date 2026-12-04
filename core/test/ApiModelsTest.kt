package org.gsio.kkt

import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

private inline fun <reified T> roundTrip(value: T): T = Json.decodeFromString(Json.encodeToString(value))

class ApiModelsTest {
    @Test
    fun chatAndStreamPreserveMetricsAndOptionalFields() {
        val metrics = GenerationMetrics(2, 3, 4.0, 5.0, 6.0, 7.0, 8.0, "{}")
        assertEquals(metrics, roundTrip(metrics))
        assertEquals(GenerationMetrics(), roundTrip(GenerationMetrics()))
        val request = ChatRequest("session", "hello")
        assertEquals(request, roundTrip(request))
        val response = ChatResponse("world", metrics, "echo")
        assertEquals(response, roundTrip(response))
        assertEquals(ChatResponse("x"), roundTrip(ChatResponse("x")))
        val event = StreamEvent("token", "text", metrics, "message", "hint", "echo")
        assertEquals(event, roundTrip(event))
        assertEquals(StreamEvent("done"), roundTrip(StreamEvent("done")))
        val message = ChatMessage(ChatRole.Assistant, "reply", true, metrics, "retry")
        assertEquals(message, roundTrip(message))
        assertEquals(ChatMessage(ChatRole.User, "hi"), roundTrip(ChatMessage(ChatRole.User, "hi")))
    }

    @Test
    fun progressTerminalStatesAndFieldsSurviveSerialization() {
        val stage = ModelLoadStage("resolve", "Resolve", "done", 20L)
        assertEquals(stage, roundTrip(stage))
        assertEquals(ModelLoadStage("x", "X"), roundTrip(ModelLoadStage("x", "X")))
        val progress = ModelLoadProgress("loading", "resolve", "loading", 50, "tiny", "error", 100, 50, 20, listOf(stage), 30)
        assertEquals(progress, roundTrip(progress))
        assertFalse(progress.isTerminal())
        assertFalse(progress.copy(state = "unknown").isTerminal())
        ModelLoadProgress.TERMINAL_STATES.forEach { assertTrue(progress.copy(state = it).isTerminal()) }
        assertEquals(ModelLoadProgress(), roundTrip(ModelLoadProgress()))
        val cancel = CancelLoadResponse(true, progress)
        assertEquals(cancel, roundTrip(cancel))
    }

    @Test
    fun healthAndSettingsPreserveAllWireValues() {
        val health =
            ServerHealthResponse(
                "echo",
                "1",
                false,
                "tiny",
                true,
                listOf("tiny"),
                "tiny",
                "2",
                "/repo",
                "echo",
                true,
                true,
                GenerationMetrics(),
                listOf("hint"),
                ModelLoadProgress(),
                10,
            )
        assertEquals(health, roundTrip(health))
        assertEquals(ServerHealthResponse("echo"), roundTrip(ServerHealthResponse("echo")))
        val request = RuntimeSettingsRequest("key", "groq", "echo", "tiny", "1", "/repo", true, true)
        assertEquals(request, roundTrip(request))
        assertEquals(RuntimeSettingsRequest(), roundTrip(RuntimeSettingsRequest()))
        val response = RuntimeSettingsResponse("echo", "auto", "tiny", "1", "/repo", listOf("tiny"), true, false, "ok")
        assertEquals(response, roundTrip(response))
        val minimal =
            RuntimeSettingsResponse(
                "echo",
                "auto",
                null,
                modelRepositoryPath = null,
                availableModels = emptyList(),
                hasOpenAiKey = false,
                hasGroqKey = false,
            )
        assertEquals(minimal, roundTrip(minimal))
        assertEquals(SessionClearResponse(true, "s"), roundTrip(SessionClearResponse(true, "s")))
        assertEquals(StopResponse(false, "s"), roundTrip(StopResponse(false, "s")))
    }
}

class ConnectionHintsTest {
    @Test
    fun errorClassificationIncludesUsefulRecoveryInstructions() {
        val cases =
            listOf(
                "Connection refused" to "Start it",
                "failed to connect" to "Start it",
                "connect broken" to "Start it",
                "timed out" to "first run",
                "TIMEOUT" to "first run",
                "404" to "different process",
                "model missing" to "TRITON_MODEL_REPOSITORY",
                "model not found" to "TRITON_MODEL_REPOSITORY",
                "metal error" to "TRITON_RUNTIME_DIR",
                "triton error" to "TRITON_RUNTIME_DIR",
                "oops" to "/health",
            )
        cases.forEach { (message, expected) ->
            assertTrue(expected in ConnectionHints.forThrowable(IllegalStateException(message), "http://test").second)
        }
        assertTrue("IllegalStateException" in ConnectionHints.forThrowable(IllegalStateException()).first)
        assertTrue("oops" in ConnectionHints.forThrowable(IllegalStateException("oops")).first)
        assertTrue("http://test" in ConnectionHints.forThrowable(IllegalStateException("connect"), "http://test").first)
    }

    @Test
    fun setupPrioritizesLocalCapabilityAndExplainsFallbacks() {
        assertEquals(1, ConnectionHints.setupHints(true, true, false, false, true).size)
        assertTrue("on-device" in ConnectionHints.setupHints(true, true, false, false, true).single())
        assertTrue("Apple Silicon" in ConnectionHints.setupHints(false, false, true, false, false).single())
        assertTrue("native bundle" in ConnectionHints.setupHints(false, false, true, false, true).single())
        assertTrue("No local" in ConnectionHints.setupHints(true, false, false, true, true).single())
        val noKeys = ConnectionHints.setupHints(false, false, false, false, true)
        assertEquals(2, noKeys.size)
        assertTrue("echo" in noKeys.last())
    }
}
