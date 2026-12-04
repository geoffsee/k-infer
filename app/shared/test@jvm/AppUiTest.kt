package org.gsio.kkt

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.v2.runComposeUiTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

@OptIn(ExperimentalTestApi::class)
class AppUiTest {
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
                onNode(hasSetTextAction()).performTextInput("Hi")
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
                onNodeWithText("Model repository path").performTextReplacement("/models")
                onNodeWithText("Model name (subdir under repository)").performTextReplacement("other")
                onNodeWithText("Backend (auto|triton-metal|openai|groq|echo)").performTextReplacement("echo")
                onNodeWithText("OpenAI API key").performTextReplacement("test-openai")
                onNodeWithText("Groq API key").performTextReplacement("test-groq")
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
