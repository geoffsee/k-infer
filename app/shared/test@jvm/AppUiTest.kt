package org.gsio.kkt

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.width
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertWidthIsAtLeast
import androidx.compose.ui.test.getUnclippedBoundsInRoot
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performKeyInput
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.pressKey
import androidx.compose.ui.test.v2.runComposeUiTest
import androidx.compose.ui.unit.dp
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

@OptIn(ExperimentalTestApi::class)
class AppUiTest {
    @Test
    fun compactWindowKeepsHeaderReadableAndModelPickerUsable() =
        runComposeUiTest {
            MockChat().use { mock ->
                val model = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
                mock.health = mock.health.copy(mode = "triton-metal ($model)", selectedModel = model)
                setContent { Box(Modifier.width(323.dp)) { App(mock.client) } }
                waitUntil { onAllNodesWithText("Model: $model").fetchSemanticsNodes().isNotEmpty() }
                assertTrue(
                    onNodeWithText("k-infer")
                        .assertIsDisplayed()
                        .assertWidthIsAtLeast(48.dp)
                        .getUnclippedBoundsInRoot()
                        .let { it.bottom - it.top } <= 36.dp,
                )
                val actionsTop = onNodeWithText("Parameters").getUnclippedBoundsInRoot().top
                for (label in listOf("Parameters", "Theme", "Settings", "New chat")) {
                    val bounds = onNodeWithText(label).getUnclippedBoundsInRoot()
                    assertEquals(actionsTop, bounds.top)
                    assertTrue(bounds.right <= 323.dp, "$label extends beyond the compact toolbar")
                    assertTrue(
                        onNodeWithText(label)
                            .assertIsDisplayed()
                            .assertWidthIsAtLeast(55.dp)
                            .getUnclippedBoundsInRoot()
                            .let { it.bottom - it.top } <= 52.dp,
                    )
                }
                onNodeWithText("Model: $model").assertIsDisplayed().assertWidthIsAtLeast(220.dp).performClick()
                waitUntil { onAllNodesWithText("published@v1").fetchSemanticsNodes().isNotEmpty() }
            }
        }

    @Test
    fun requestPanelValidatesAndKeepsValuesWhenClosed() =
        runComposeUiTest {
            MockChat().use { mock ->
                mock.health = mock.health.copy(mode = "triton-metal (gx)", supportsChatParameters = true)
                setContent { App(mock.client) }
                if (onAllNodesWithText("Request parameters").fetchSemanticsNodes().isEmpty()) {
                    onNodeWithText("Parameters").performClick()
                }
                onNodeWithTag("chat-composer").performTextInput("Hi")
                onNodeWithText("Max output tokens").performTextReplacement("0")
                onNodeWithText("Send").assertIsNotEnabled()
                onNodeWithText("Max output tokens").performTextReplacement("512")
                onNodeWithText("Temperature (0–2)").performTextReplacement("0.7")
                onNodeWithText("Close").performClick()
                onNodeWithText("Send").assertIsEnabled().performClick()
                waitUntil(timeoutMillis = 10_000) { onAllNodesWithText("Hello").fetchSemanticsNodes().isNotEmpty() }
                val sent = mock.requests.single { it.url.encodedPath == "/chat/stream" }
                val body = (sent.body as io.ktor.http.content.TextContent).text
                assertTrue(body.contains("\"maxTokens\":512"))
                assertTrue(body.contains("\"temperature\":0.7"))
                onNodeWithText("Parameters •").performClick()
                onNodeWithText("512").assertIsDisplayed()
                onNodeWithText("Reset to defaults").performClick()
                onNodeWithText("Parameters").assertIsDisplayed()
                assertTrue(mock.requests.none { it.url.encodedPath == "/settings" })
            }
        }

    @Test
    fun commandEnterSendsOnce() =
        runComposeUiTest {
            MockChat().use { mock ->
                mock.chatStream = """{"type":"status","mode":"triton-metal (gx-model@v1)"}""" + mock.chatStream
                setContent { App(mock.client) }
                val composer = onNodeWithTag("chat-composer")
                composer.performTextInput("Hi")
                composer.performKeyInput {
                    keyDown(Key.MetaLeft)
                    pressKey(Key.Enter)
                    keyUp(Key.MetaLeft)
                }
                waitUntil(timeoutMillis = 10_000) { onAllNodesWithText("Hello").fetchSemanticsNodes().isNotEmpty() }
                onNodeWithText("gx-model@v1").assertIsDisplayed()
                assertEquals(1, mock.requests.count { it.url.encodedPath == "/chat/stream" })
            }
        }

    @Test
    fun switchingThemePreservesDraftAndSavesLocally() =
        runComposeUiTest {
            MockChat().use { mock ->
                var saved: String? = null
                val theme = ThemeState(null) { saved = it }
                setContent {
                    CompositionLocalProvider(LocalThemeState provides theme) { App(mock.client) }
                }
                onNodeWithTag("chat-composer").performTextInput("Unsent draft")
                onNodeWithText("Theme").performClick()
                onNodeWithText("Dracula").performClick()
                waitForIdle()
                onNodeWithText("Unsent draft").assertIsDisplayed()
                assertEquals("Dracula", saved)
                assertEquals(theme.palette, ThemeState(saved).palette)
                assertTrue(mock.requests.none { it.url.encodedPath == "/settings" })
            }
        }

    @Test
    fun chatRendersSendsSelectsModelsAndOpensSettings() =
        runComposeUiTest {
            MockChat().use { mock ->
                mock.health =
                    mock.health.copy(
                        availableModels = listOf("tiny", "other"),
                        selectedModel = "tiny",
                        hasOpenAiKey = true,
                        hasGroqKey = true,
                        lastMetrics = GenerationMetrics(outputTokensPerSec = 3.5),
                    )
                setContent { App(mock.client) }
                waitUntil { mock.requests.any { it.url.encodedPath == "/health" } }
                waitForIdle()
                onNodeWithText("Mode: echo").assertIsDisplayed()
                onNodeWithText("keys: openai groq").assertIsDisplayed()
                onNodeWithText("Send").assertIsNotEnabled()
                onNodeWithTag("chat-composer").performTextInput("Hi")
                onNodeWithText("Send").assertIsEnabled().performClick()
                waitUntil(timeoutMillis = 10_000) { onAllNodesWithText("Hello").fetchSemanticsNodes().isNotEmpty() }
                onNodeWithText("Hello").assertIsDisplayed()
                onNodeWithText("New chat").performClick()
                waitUntil { mock.requests.any { it.url.encodedPath.startsWith("/sessions/") } }
                waitForIdle()
                onNodeWithText("Model: tiny").performClick()
                waitUntil { onAllNodesWithText("published@v1").fetchSemanticsNodes().isNotEmpty() }
                onNodeWithText("raw (snapshot only)").assertIsNotEnabled()
                onNodeWithText("published@v1").performClick()
                waitUntil { mock.requests.any { it.url.encodedPath == "/settings" } }
                waitForIdle()
                onNodeWithText("Settings").performClick()
                onNodeWithText("Server URL").assertIsDisplayed()
                onNodeWithText("Server URL").performTextReplacement("http://mock/")
                onNodeWithText("Automatic").performClick()
                onNodeWithText("Server model (Triton)").performClick()
                assertTrue(onAllNodesWithText("API Token").fetchSemanticsNodes().isEmpty())
                onNodeWithText("Server model (Triton)").performClick()
                onNodeWithText("Groq").performClick()
                onNodeWithText("API Token").performTextReplacement("gsk_test")
                onNodeWithText("Save").performClick()
                waitForIdle()
                onNodeWithText("Settings").performClick()
                onNodeWithText("Cancel").performClick()
            }
        }

    @Test
    fun settingsErrorsRemainVisibleAndDismissible() =
        runComposeUiTest {
            MockChat().use { mock ->
                mock.failingPaths = setOf("/settings")
                var dismissed = false
                setContent {
                    MaterialTheme { SettingsDialog(mock.client, null, { dismissed = true }, {}) }
                }
                onNodeWithText("Save").performClick()
                waitUntil { mock.requests.isNotEmpty() }
                waitForIdle()
                onNodeWithText("Save").assertIsDisplayed()
                onNodeWithText("Cancel").performClick()
                assertTrue(dismissed)
            }
        }

    @Test
    fun gateDisplaysProgressStagesErrorsAndActions() =
        runComposeUiTest {
            val progress = mutableStateOf<ModelLoadProgress?>(null)
            val waiting = mutableStateOf(true)
            val error = mutableStateOf<String?>(null)
            var cancelCount = 0
            var retryCount = 0
            var continueCount = 0
            setContent {
                MaterialTheme {
                    ModelLoadGateScreen(
                        "k-infer",
                        progress.value,
                        waiting.value,
                        error.value,
                        GateActions({ cancelCount++ }, { retryCount++ }, { continueCount++ }),
                    )
                }
            }
            onNodeWithText("Connecting to chat server…").assertIsDisplayed()
            runOnIdle {
                waiting.value = false
                progress.value =
                    ModelLoadProgress(
                        state = "loading",
                        message = "Loading weights",
                        percent = 50,
                        bytesLoaded = 512,
                        totalBytes = 1024,
                        etaMs = 2000,
                        stages =
                            listOf(
                                ModelLoadStage("a", "Resolve", "done", durationMs = 5),
                                ModelLoadStage("b", "Weights", "active"),
                                ModelLoadStage("c", "Warmup", "pending"),
                                ModelLoadStage("d", "Failed", "failed"),
                                ModelLoadStage("e", "Skipped", "skipped"),
                            ),
                    )
            }
            onNodeWithText("Loading weights").assertIsDisplayed()
            onNodeWithText("✓ Resolve (5ms)").assertIsDisplayed()
            onNodeWithText("Cancel load").performClick()
            runOnIdle {
                progress.value = progress.value!!.copy(percent = null)
                error.value = "Load failed"
            }
            onNodeWithText("Load failed").assertIsDisplayed()
            onNodeWithText("Retry").performClick()
            onNodeWithText("Continue anyway").performClick()
            assertEquals(1, cancelCount)
            assertEquals(1, retryCount)
            assertEquals(1, continueCount)
            runOnIdle { progress.value = ModelLoadProgress(state = "failed") }
            onNodeWithText("Loading model…").assertIsDisplayed()
        }

    @Test
    fun inlineLoadProgressAndReadyGate() =
        runComposeUiTest {
            MockChat().use { mock ->
                val progress =
                    mutableStateOf(
                        ModelLoadProgress(
                            state = "loading",
                            message = "Loading",
                            percent = 30,
                            stages = listOf(ModelLoadStage("a", "Weights", "active"), ModelLoadStage("b", "Resolve", "done")),
                        ),
                    )
                var cancelled = false
                setContent {
                    MaterialTheme {
                        ModelLoadInlineProgress(progress.value) { cancelled = true }
                        ModelLoadGate(mock.client, onReady = { Text("Ready content") })
                    }
                }
                waitUntil { mock.requests.isNotEmpty() }
                waitForIdle()
                onNodeWithText("Ready content").assertIsDisplayed()
                onNodeWithText("→ Weights").assertIsDisplayed()
                onNodeWithText("Cancel").performClick()
                assertTrue(cancelled)
                runOnIdle { progress.value = progress.value.copy(percent = null) }
                waitForIdle()
                runOnIdle { progress.value = ModelLoadProgress(state = "ready") }
                waitForIdle()
            }
        }
}
