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
                state.openAiKey = "test-openai"
                state.groqKey = "test-groq"
                state.baseUrl = " http://mock/ "
                var saved = false
                state.save { saved = true }
                assertTrue(saved)
                assertEquals("http://mock", mock.client.baseUrl)
                assertEquals("tiny", state.modelName)
                assertEquals("/models", state.modelRepo)
                val empty = SettingsState(mock.client, null)
                assertEquals("auto", empty.backend)
                mock.failingPaths = setOf("/settings")
                empty.save { error("Save must fail") }
                assertFalse(empty.busy)
                assertTrue(empty.error.orEmpty().contains(" — "))
            }
        }
}
