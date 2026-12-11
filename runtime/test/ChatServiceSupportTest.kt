package org.gsio.kkt.runtime

import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.ModelLoadStage
import org.gsio.kkt.StreamEvent
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ChatServiceSupportTest {
    @Test
    fun promptPreservesRolesAndSelectsLastUser() {
        val messages = listOf("system" to "rules", "tool" to "ignored", "user" to "one", "assistant" to "two", "user" to "three")
        val input = ChatInput.fromMessages(messages, 7, 0.4f)
        assertEquals(listOf("user" to "one", "assistant" to "two"), input.history)
        assertEquals(7, input.maxTokens)
        assertEquals(0.4f, input.temperature)
        assertEquals(
            "<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\none<|im_end|>\n" +
                "<|im_start|>assistant\ntwo<|im_end|>\n<|im_start|>user\nthree<|im_end|>\n<|im_start|>assistant\n",
            buildChatMlPrompt(input),
        )
        val trailingAssistant = ChatInput.fromMessages(listOf("user" to "one", "assistant" to "two"), 1, 0f)
        assertEquals(SYSTEM_PROMPT, trailingAssistant.system)
        assertEquals(2, trailingAssistant.history.size)
        assertEquals("one", trailingAssistant.user)
    }

    @Test
    fun disablingThinkingPrefillsTheAssistantTurn() {
        val input = ChatInput.fromMessages(listOf("user" to "hello"), null, 0f)
        assertEquals(buildChatMlPrompt(input) + "<think></think>", buildChatMlPrompt(input, enableThinking = false))
    }

    @Test
    fun chunkingPreservesTextAndUsesNearbyWordBoundary() =
        runBlocking<Unit> {
            assertEquals(4, nextChunkEnd("tiny", 0))
            assertEquals(19, nextChunkEnd("abcdefghijklmnopqr rest", 0))
            assertEquals(16, nextChunkEnd("a".repeat(50), 0))
            assertEquals(16, nextChunkEnd("a".repeat(41) + " rest", 0))
            for (text in listOf("", "short", "long words ".repeat(20), "a".repeat(50))) {
                val events = flow<StreamEvent> { emitChunks(text) }.toList()
                assertEquals(text, events.joinToString("") { it.text.orEmpty() })
                assertTrue(events.all { it.type == "token" })
                assertTrue(events.isNotEmpty())
            }
        }

    @Test
    fun sessionHistoryRetainsSixMostRecentTurns() {
        val sessions = ChatSessionState()
        val history = sessions.history("s")
        repeat(10) { appendTurn(history, "user-$it", "assistant-$it") }
        assertEquals(12, history.size)
        assertEquals("user" to "user-4", history.first())
        assertEquals("assistant" to "assistant-9", history.last())
        assertTrue(sessions.clearSession("s"))
        assertTrue(sessions.history("s").isEmpty())
        sessions.close()
    }

    @Test
    fun cancellingLoadingStagesPublishesTerminalSnapshot() =
        runBlocking<Unit> {
            val loader = MetalModelLoader(RuntimeConfig(initialBackend = PreferredBackend.Echo), null)
            try {
                assertEquals("idle", loader.cancelMetalLoad().state)
                loader.publish(
                    ModelLoadProgress(
                        state = "loading",
                        etaMs = 100,
                        stages =
                            listOf(
                                ModelLoadStage("done", "Done", "done"),
                                ModelLoadStage("current", "Current", "active"),
                                ModelLoadStage("next", "Next", "pending"),
                            ),
                    ),
                )
                val stream = async(start = CoroutineStart.UNDISPATCHED) { loader.streamModelLoad().toList() }
                val cancelled = loader.cancelMetalLoad()
                assertEquals("cancelled", cancelled.state)
                assertNull(cancelled.etaMs)
                assertNotNull(cancelled.error)
                assertEquals(listOf("done", "failed", "skipped"), cancelled.stages.map { it.state })
                assertEquals(listOf("loading", "cancelled"), withTimeout(2000) { stream.await() }.map { it.state })
            } finally {
                loader.close()
            }
        }

    @Test
    fun generationIsBlockedWhileLocalModelLoads() =
        runBlocking<Unit> {
            val config = RuntimeConfig(null, null, PreferredBackend.Auto)
            val loader = MetalModelLoader(config, null)
            val cloud = CloudLlmClient()
            try {
                val generation = ChatGeneration(config, loader, cloud, Meter.None, ChatSessionState())
                loader.publish(ModelLoadProgress(state = "loading", message = "Please wait"))
                val events = generation.streamReply("s", "hello").toList()
                assertEquals(1, events.size)
                assertEquals("loading", events.single().mode)
                assertEquals("Please wait", events.single().message)
                val messages = listOf("user" to "hello")
                val input = ChatInput.fromMessages(messages, 1, 0f)
                assertFailsWith<IllegalStateException> { generation.generateFromMessages(messages, input) }
                loader.publish(ModelLoadProgress(state = "loading"))
                assertEquals(
                    "Local model is still loading…",
                    generation
                        .streamReply("s", "hello")
                        .toList()
                        .single()
                        .message,
                )
            } finally {
                loader.close()
                cloud.close()
            }
        }

    @Test
    fun uncachedVersionFailsBeforeNativeLoadingAndStaleOperationDoesNothing() =
        runBlocking<Unit> {
            val root = Files.createTempDirectory("load-failure")
            val config = RuntimeConfig(null, null, PreferredBackend.Auto, "test-${root.fileName}", root.toString(), "not-cached")
            val loader = MetalModelLoader(config, null)
            try {
                assertTrue(
                    loader
                        .requestMetalLoad(
                            config.snapshot().modelName,
                            root.toString(),
                            "settings",
                        ).startsWith("Loading local Metal model `"),
                )
                val terminal = withTimeout(5000) { loader.streamModelLoad().toList().last() }
                assertEquals("failed", terminal.state)
                assertTrue(terminal.error.orEmpty().contains("no model store"))
                assertNotNull(terminal.lastLoadMs)
                val before = loader.modelLoadProgress()
                loader.invalidate()
                MetalLoadOperation(loader, MetalLoadRequest(root.toString(), null, null, "startup"), 0, ModelLoadProgressBuilder()).run()
                assertEquals(before, loader.modelLoadProgress())
                assertEquals("Loading local Metal model…", loader.requestMetalLoad(config.snapshot().modelName, root.toString(), "startup"))
                assertEquals("failed", withTimeout(5000) { loader.streamModelLoad().toList().last() }.state)
            } finally {
                loader.invalidate()
                loader.close()
                root.toFile().deleteRecursively()
            }
        }

    @Test
    fun localModelThatCannotStartPublishesNativeFailure() =
        runBlocking<Unit> {
            val root = Files.createTempDirectory("native-failure")
            Files.createDirectories(root.resolve("tiny"))
            Files.writeString(root.resolve("tiny/config.pbtxt"), "name: \"tiny\"")
            val config = RuntimeConfig(null, null, PreferredBackend.TritonMetal, "tiny", root.toString())
            val requested = mutableListOf<Pair<String, String?>>()
            val loader =
                MetalModelLoader(config, null) { repository, modelName, progress ->
                    requested.add(repository to modelName)
                    progress.onProgress(TritonLoadUpdate("server", "Loading weights", 40))
                    null
                }
            try {
                loader.requestMetalLoad("tiny", root.toString(), "settings")
                val updates = withTimeout(5000) { loader.streamModelLoad().toList() }
                val terminal = updates.last()
                assertEquals("failed", terminal.state)
                assertEquals("Loading weights", terminal.message)
                assertEquals("tiny", terminal.modelName)
                assertEquals("failed", terminal.stages.first { it.id == "server" }.state)
                assertEquals(listOf<Pair<String, String?>>(root.toAbsolutePath().toString() to "tiny"), requested)
            } finally {
                loader.close()
                root.toFile().deleteRecursively()
            }
        }

    @Test
    fun loadCancelledDuringNativeCreationIsNotPublished() =
        runBlocking<Unit> {
            val root = Files.createTempDirectory("native-cancel")
            Files.createDirectories(root.resolve("tiny"))
            Files.writeString(root.resolve("tiny/config.pbtxt"), "name: \"tiny\"")
            val config = RuntimeConfig(null, null, PreferredBackend.Auto, "tiny", root.toString())
            lateinit var loader: MetalModelLoader
            loader =
                MetalModelLoader(config, null) { _, _, progress ->
                    loader.cancelMetalLoad()
                    progress.onProgress(TritonLoadUpdate("server", "ignored after cancel", 50))
                    null
                }
            try {
                loader.requestMetalLoad(null, null, "startup")
                val terminal = withTimeout(5000) { loader.streamModelLoad().toList().last() }
                assertEquals("cancelled", terminal.state)
                loader.close()
                assertEquals("cancelled", loader.modelLoadProgress().state)
            } finally {
                loader.close()
                root.toFile().deleteRecursively()
            }
        }
}
