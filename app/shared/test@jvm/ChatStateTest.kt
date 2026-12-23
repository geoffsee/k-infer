package org.gsio.kkt

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

class ChatStateTest {
    @Test
    fun repliesKeepTheirOwnModelAfterSelectionChanges() =
        runBlocking {
            MockChat().use { mock ->
                val state = ChatState(mock.client, this)
                val tokens = mock.chatStream
                mock.health = mock.health.copy(selectedModel = "next")
                mock.chatStream = """{"type":"status","mode":"groq","modelName":"served"}""" + tokens
                state.draft = "first"
                state.send()
                state.streamJob?.join()
                mock.chatStream = """{"type":"status","mode":"groq"}""" + tokens
                state.draft = "second"
                state.send()
                state.streamJob?.join()
                assertEquals(listOf("served", "next"), state.messages.filter { it.role == ChatRole.Assistant }.map { it.modelName })
            }
        }

    @Test
    fun customizedDraftWaitsForParameterSupport() =
        runBlocking {
            MockChat().use { mock ->
                val state = ChatState(mock.client, this)
                state.fields = ParameterFields(tokens = "100")
                state.draft = "keep me"
                state.send()
                assertTrue(mock.requests.isEmpty())
                mock.health = mock.health.copy(mode = "openai")
                state.refreshHealth()
                state.send()
                assertEquals("keep me", state.draft)
                assertTrue(state.messages.isEmpty())
                assertFalse(state.validParameters)
                assertTrue(mock.requests.all { it.url.encodedPath == "/health" })
                mock.health = mock.health.copy(supportsChatParameters = true)
                state.refreshHealth()
                state.send()
                state.streamJob?.join()
                assertEquals("Hello", state.messages.last().text)
            }
        }

    @Test
    fun emptyReplyPlaceholderStaysOutOfCompletionHistory() =
        runBlocking {
            MockChat().use { mock ->
                val state = ChatState(mock.client, this)
                mock.health = mock.health.copy(mode = "triton-metal (gx)")
                mock.chatStream = """{"type":"done"}"""
                state.draft = "first"
                state.send()
                state.streamJob?.join()
                assertEquals("(empty reply)", state.messages.last().text)
                state.fields = ParameterFields(tokens = "100")
                state.draft = "second"
                state.send()
                state.streamJob?.join()
                val sent = mock.requests.single { it.url.encodedPath == "/v1/chat/completions" }
                val request =
                    kotlinx.serialization.json.Json.decodeFromString<OpenAiChatCompletionRequest>(
                        (sent.body as io.ktor.http.content.TextContent).text,
                    )
                assertEquals(listOf("first", "", "second"), request.messages.map { it.content })
            }
        }

    @Test
    fun olderLocalServersUseCompletionsAndKeepHistoryUntilNewChat() =
        runBlocking {
            MockChat().use { mock ->
                mock.health = mock.health.copy(mode = "triton-metal (gx)")
                val state = ChatState(mock.client, this)
                state.refreshHealth()
                state.draft = "first"
                state.send()
                state.streamJob?.join()
                state.fields = ParameterFields("512", "0.5", "Be brief", false)
                state.draft = "second"
                state.send()
                state.streamJob?.join()
                assertEquals("Custom", state.messages.last().text)
                assertEquals("gx", state.messages.last().modelName)
                val sent = mock.requests.single { it.url.encodedPath == "/v1/chat/completions" }
                val request =
                    kotlinx.serialization.json.Json.decodeFromString<OpenAiChatCompletionRequest>(
                        (sent.body as io.ktor.http.content.TextContent).text,
                    )
                assertEquals(listOf("Be brief", "first", "Hello", "second"), request.messages.map { it.content })
                assertEquals(512, request.maxTokens)
                assertEquals(0.5, request.temperature)
                assertEquals(false, request.chatTemplateKwargs?.enableThinking)
                state.fields = ParameterFields()
                state.draft = "third"
                state.send()
                state.streamJob?.join()
                assertEquals(2, mock.requests.count { it.url.encodedPath == "/v1/chat/completions" })
                state.newChat()
                coroutineContext[Job]!!.children.toList().forEach { it.join() }
                state.draft = "fresh"
                state.send()
                state.streamJob?.join()
                assertEquals(2, mock.requests.count { it.url.encodedPath == "/chat/stream" })
            }
        }

    @Test
    fun healthAndLoadTransitions() =
        runBlocking {
            MockChat().use { mock ->
                val state = ChatState(mock.client, this)
                state.watchModelLoad()
                mock.health = mock.health.copy(modelLoad = ModelLoadProgress(state = "loading", message = "Loading"))
                state.refreshHealth()
                assertEquals(1, state.loadStreamEpoch)
                assertEquals("Loading", state.statusNote)
                state.refreshHealth()
                assertEquals(1, state.loadStreamEpoch)
                state.watchModelLoad()
                assertTrue(mock.requests.any { it.url.encodedPath == "/model/load/stream" })
                mock.failingPaths = setOf("/health")
                state.refreshHealth()
                assertEquals(null, state.health)
                assertTrue(state.statusNote.contains(" — "))
            }
        }

    @Test
    fun sendingTracksTokensMetricsErrorsAndNewSessions() =
        runBlocking {
            MockChat().use { mock ->
                val scope = CoroutineScope(Dispatchers.Unconfined + Job())
                try {
                    val state = ChatState(mock.client, scope)
                    state.send()
                    assertTrue(state.messages.isEmpty())
                    state.sending = true
                    state.draft = "blocked"
                    state.send()
                    assertEquals("blocked", state.draft)
                    state.sending = false
                    mock.chatStream =
                        """{"type":"status","mode":"echo"}
                    |{"type":"token","text":"A"}
                    |{"type":"metrics","metrics":{"generatedTokens":1,"outputTokensPerSec":2.5}}
                    |{"type":"error","message":"Oops","hint":"Try again"}
                    |{"type":"done"}
                        """.trimMargin()
                    state.send()
                    state.streamJob?.join()
                    assertFalse(state.sending)
                    assertEquals("", state.draft)
                    assertEquals("Oops", state.messages.last().text)
                    assertEquals("Try again", state.messages.last().errorHint)
                    assertEquals(1, state.lastMetrics?.generatedTokens)
                    val oldSession = state.sessionId
                    state.newChat()
                    scope.coroutineContext[Job]!!
                        .children
                        .toList()
                        .forEach { it.join() }
                    assertNotEquals(oldSession, state.sessionId)
                    assertTrue(state.messages.isEmpty())
                    state.modelMenuOpen = true
                    state.selectModel("tiny")
                    scope.coroutineContext[Job]!!
                        .children
                        .toList()
                        .forEach { it.join() }
                    assertFalse(state.modelMenuOpen)
                    state.cancelLoad()
                    scope.coroutineContext[Job]!!
                        .children
                        .toList()
                        .forEach { it.join() }
                    assertTrue(mock.requests.any { it.url.encodedPath == "/model/load/cancel" })
                } finally {
                    scope.cancel()
                }
            }
        }

    @Test
    fun stoppingFinalizesOnlyTheStreamingTail() =
        runBlocking {
            MockChat().use { mock ->
                val scope = CoroutineScope(Dispatchers.Unconfined + Job())
                try {
                    val state = ChatState(mock.client, scope)
                    state.messages = listOf(ChatMessage(ChatRole.User, "Hi"), ChatMessage(ChatRole.Assistant, "", streaming = true))
                    state.streamJob = Job()
                    state.sending = true
                    state.stop()
                    scope.coroutineContext[Job]!!
                        .children
                        .toList()
                        .forEach { it.join() }
                    assertEquals("(stopped)", state.messages.last().text)
                    assertFalse(state.messages.last().streaming)
                    assertFalse(state.sending)
                    state.messages = listOf(ChatMessage(ChatRole.Assistant, "partial", streaming = true))
                    state.stop()
                    scope.coroutineContext[Job]!!
                        .children
                        .toList()
                        .forEach { it.join() }
                    assertEquals("partial", state.messages.single().text)
                } finally {
                    scope.cancel()
                }
            }
        }

    @Test
    fun settingsSendTokenToOnlyOneProvider() =
        runBlocking {
            MockChat().use { mock ->
                val state = SettingsState(mock.client, null)

                suspend fun save(token: String): RuntimeSettingsRequest {
                    state.apiToken = token
                    state.save {}
                    val body = mock.requests.last().body as io.ktor.http.content.TextContent
                    return kotlinx.serialization.json.Json
                        .decodeFromString<RuntimeSettingsRequest>(body.text)
                }
                state.apiToken = "unknown"
                state.save { error("Ambiguous token") }
                assertTrue(mock.requests.isEmpty())
                val auto = RuntimeSettingsRequest(preferredBackend = "auto")
                assertEquals(auto, save(" "))
                assertEquals(auto.copy(openAiApiKey = "sk-test"), save(" sk-test "))
                assertEquals(auto.copy(groqApiKey = "gsk_test"), save("gsk_test"))
                state.backend = "groq"
                assertEquals(auto.copy(preferredBackend = "groq", groqApiKey = "custom"), save("custom"))
            }
        }

    @Test
    fun changingServersOnlyChecksHealthAndKeepsPreviousConnectionOnFailure() =
        runBlocking {
            MockChat().use { mock ->
                val state = SettingsState(mock.client, mock.health)
                state.apiToken = "sk-test"
                state.baseUrl = "https://other/"
                mock.failingPaths = setOf("/health")
                state.save { error("Unreachable server") }
                assertEquals("http://mock", mock.client.baseUrl)
                mock.failingPaths = emptySet()
                state.save {}
                assertEquals("https://other", mock.client.baseUrl)
                assertEquals(listOf("https://other/health", "https://other/health"), mock.requests.map { it.url.toString() })
            }
        }

    @Test
    fun settingsPreserveOptionalValuesAndRecoverFromFailure() =
        runBlocking {
            MockChat().use { mock ->
                val state =
                    SettingsState(
                        mock.client,
                        ServerHealthResponse(
                            mode = "echo",
                            preferredBackend = "echo",
                            modelRepositoryPath = "/models",
                            selectedModel = "tiny",
                        ),
                    )
                state.baseUrl = " http://mock/ "
                var saved = false
                state.save { saved = true }
                assertTrue(saved)
                assertEquals("http://mock", mock.client.baseUrl)
                val body = mock.requests.single().body as io.ktor.http.content.TextContent
                assertEquals(
                    RuntimeSettingsRequest(preferredBackend = "echo"),
                    kotlinx.serialization.json.Json
                        .decodeFromString<RuntimeSettingsRequest>(body.text),
                )
                val empty = SettingsState(mock.client, null)
                assertEquals("auto", empty.backend)
                mock.failingPaths = setOf("/settings")
                empty.save { error("Save must fail") }
                assertFalse(empty.busy)
                assertTrue(empty.error.orEmpty().contains(" — "))
            }
        }
}
