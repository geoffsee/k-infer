package org.gsio.kkt

import androidx.compose.material3.Text
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.v2.runComposeUiTest
import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

@OptIn(ExperimentalTestApi::class)
class DesktopUiTest {
    @Test
    fun desktopServerSelection() {
        val root =
            java.nio.file.Files
                .createTempDirectory("desktop-server")
        val file = root.resolve(".env.secrets")
        try {
            assertEquals(null, desktopServerUrl(null, root))
            java.nio.file.Files
                .writeString(file, "K_INFER_SERVER_URL=https://remote.example/\n")
            assertEquals("https://remote.example", desktopServerUrl(null, root))
            assertEquals("https://other.example", desktopServerUrl("https://other.example", root))
            assertEquals(null, desktopServerUrl("", root))
        } finally {
            java.nio.file.Files
                .deleteIfExists(file)
            java.nio.file.Files
                .deleteIfExists(root)
        }
    }

    private fun mockClient(): ChatClient {
        val engine =
            MockEngine { request ->
                val body =
                    when (request.url.encodedPath) {
                        "/health" -> "{\"mode\":\"echo\"}"
                        else -> "{}"
                    }
                respond(body, HttpStatusCode.OK, headersOf(HttpHeaders.ContentType, "application/json"))
            }
        val http = HttpClient(engine) { install(ContentNegotiation) { json(Json { ignoreUnknownKeys = true }) } }
        return ChatClient("http://mock", http)
    }

    @Test
    fun bootStateReportsProgressAndFailures() =
        runBlocking {
            val state = DesktopBootState()
            val statuses = mutableListOf<String>()
            state.start { report ->
                report("Checking")
                statuses += state.status
            }
            assertEquals(BootPhase.WaitingModel, state.phase)
            assertEquals(listOf("Checking"), statuses)
            state.start { error("no root") }
            assertEquals(BootPhase.Failed, state.phase)
            assertTrue(state.error.orEmpty().contains("\n"))
        }

    @Test
    fun bootScreensRetryAndReachChat() =
        runComposeUiTest {
            val state = DesktopBootState()
            val release = CompletableDeferred<Unit>()
            var attempts = 0
            setContent {
                DesktopContent(state, { report ->
                    attempts++
                    report("Starting local chat server…")
                    if (attempts == 1) error("launch failed")
                    runBlocking { release.await() }
                }, mockClient())
            }
            waitUntil { state.phase == BootPhase.Failed }
            onNodeWithText("Retry").performClick()
            waitUntil(timeoutMillis = 5_000) { onAllNodesWithText("Starting local chat server…").fetchSemanticsNodes().isNotEmpty() }
            release.complete(Unit)
            waitUntil(timeoutMillis = 10_000) { onAllNodesWithText("Mode: echo").fetchSemanticsNodes().isNotEmpty() }
            onNodeWithText("k-infer").assertIsDisplayed()
            assertEquals(2, attempts)
        }

    @Test
    fun serverLifecycleClosesOnDispose() =
        runComposeUiTest {
            val shown = mutableStateOf(true)
            var closed = 0
            setContent {
                if (shown.value) ServerLifecycle(AutoCloseable { closed++ }) else Text("gone")
            }
            runOnIdle { shown.value = false }
            onNodeWithText("gone").assertIsDisplayed()
            assertEquals(1, closed)
        }
}
