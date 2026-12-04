package org.gsio.kkt

import io.ktor.http.HttpMethod
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ChatClientTest {
    @Test
    fun requestsAndStreamingRecords() =
        runBlocking {
            MockChat().use { mock ->
                val client = mock.client
                client.updateBaseUrl(" http://mock/ ")
                assertEquals("http://mock", client.baseUrl)
                assertEquals("echo", client.health().mode)
                assertEquals("echo", client.applySettings(RuntimeSettingsRequest(preferredBackend = "echo")).mode)
                assertTrue(client.clearSession("session").cleared)
                client.stop("session")
                assertTrue(client.cancelModelLoad().cancelled)
                assertEquals("Hello", client.send("session", "Hi").reply)
                assertEquals(listOf("token", "done"), client.stream("session", "Hi").toList().map { it.type })
                assertEquals(listOf("ready"), client.modelLoadStream().toList().map { it.state })
                assertEquals(HttpMethod.Delete, mock.requests.first { it.url.encodedPath == "/sessions/session" }.method)
                assertTrue(
                    mock.requests.filter { it.method == HttpMethod.Post }.all {
                        it.url.host == "mock"
                    },
                )
            }
        }

    @Test
    fun streamFailuresBecomeDiagnosticEvents() =
        runBlocking {
            MockChat().use { mock ->
                mock.failingPaths = setOf("/chat/stream", "/model/load/stream")
                val event =
                    mock.client
                        .stream("session", "Hi")
                        .toList()
                        .single()
                assertEquals("error", event.type)
                assertTrue(event.hint.orEmpty().isNotBlank())
                val progress =
                    mock.client
                        .modelLoadStream()
                        .toList()
                        .single()
                assertEquals("failed", progress.state)
                assertEquals("Could not stream model-load progress.", progress.error)
                mock.failingPaths = emptySet()
                mock.chatStream = "invalid json"
                mock.loadStream = "invalid json"
                assertEquals(
                    "error",
                    mock.client
                        .stream("session", "Hi")
                        .toList()
                        .single()
                        .type,
                )
                assertEquals(
                    "failed",
                    mock.client
                        .modelLoadStream()
                        .toList()
                        .single()
                        .state,
                )
            }
        }
}
