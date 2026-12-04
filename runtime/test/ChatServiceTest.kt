package org.gsio.kkt.runtime

import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.gsio.kkt.RuntimeSettingsRequest
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ChatServiceTest {
    @Test
    fun echoStreamsTrimmedTextAndMetersSuccessfulTurns() =
        runBlocking<Unit> {
            val recorded = mutableListOf<Usage>()
            ChatService(
                config = RuntimeConfig(initialBackend = PreferredBackend.Echo),
                meter = Meter { recorded.add(it) },
                startMetalAsync = false,
            ).use { chat ->
                val session = chat.newSessionId()
                assertTrue(session.matches(Regex("session-[a-f0-9]{8}")))
                assertFalse(chat.clearSession(session))
                val events = chat.streamReply(session, "  hello world  ").toList()
                assertEquals("status", events.first().type)
                assertEquals("echo", events.first().mode)
                assertEquals("done", events.last().type)
                assertEquals("(echo) You said: hello world", events.filter { it.type == "token" }.joinToString("") { it.text.orEmpty() })
                val reply = chat.reply(session, "second")
                assertEquals("(echo) You said: second", reply.reply)
                assertEquals("echo", reply.mode)
                assertNull(reply.metrics)
                assertEquals(2, recorded.size)
                assertTrue(recorded.all { it.backend == "echo" && it.model == "echo" && it.totalTokens > 0 && it.latencyMs >= 0 })
                assertTrue(chat.clearSession(session))
                assertFalse(chat.clearSession(session))
            }
        }

    @Test
    fun statelessGenerationRequiresUserAndDoesNotCreateSession() =
        runBlocking<Unit> {
            ChatService(RuntimeConfig(initialBackend = PreferredBackend.Echo), startMetalAsync = false).use { chat ->
                assertFailsWith<IllegalArgumentException> { chat.streamReply("s", " \n ").toList() }
                assertFailsWith<IllegalStateException> { chat.generateFromMessages(listOf("system" to "rules")) }
                val response =
                    chat.generateFromMessages(
                        listOf("system" to "rules", "user" to "first", "assistant" to "answer", "user" to "last"),
                        maxTokens = 4,
                        temperature = 0.5f,
                    )
                assertEquals("(echo) You said: last", response.reply)
                assertFalse(chat.clearSession("s"))
            }
        }

    @Test
    fun settingsAndHealthReportSelectionKeysAndCapabilities() =
        runBlocking<Unit> {
            val root = Files.createTempDirectory("chat-models")
            try {
                Files.createDirectory(root.resolve("tiny"))
                Files.writeString(root.resolve("tiny/config.pbtxt"), """parameters { key: "task" value: { string_value: "embed" } }""")
                val config = RuntimeConfig(initialBackend = PreferredBackend.Echo, initialModelRepositoryPath = root.toString())
                ChatService(config, startMetalAsync = false).use { chat ->
                    assertNull(chat.metalOrNull())
                    assertEquals("idle", chat.modelLoadProgress().state)
                    assertEquals(listOf("idle"), chat.streamModelLoad().toList().map { it.state })
                    assertEquals("idle", chat.cancelMetalLoad().state)
                    val original = chat.health()
                    assertEquals("echo", original.mode)
                    assertTrue(original.serverReady)
                    assertEquals(false, original.modelReady)
                    assertNull(original.selectedModel)
                    assertTrue("tiny" in original.availableModels)
                    assertTrue("tiny" to "embed" in chat.listModelCapabilities())
                    assertNull(chat.applySettings(RuntimeSettingsRequest(openAiApiKey = "key")).message)
                    val updated =
                        chat.applySettings(
                            RuntimeSettingsRequest(modelName = "tiny", modelVersion = "v1", groqApiKey = "groq"),
                        )
                    assertEquals("tiny", updated.selectedModel)
                    assertEquals("v1", updated.modelVersion)
                    assertTrue(updated.hasOpenAiKey)
                    assertTrue(updated.hasGroqKey)
                    assertEquals("Cloud/echo backend selected; local Metal unloaded.", updated.message)
                    assertEquals("skipped", chat.modelLoadProgress().state)
                    val health = chat.health()
                    assertEquals("tiny", health.selectedModel)
                    assertEquals("v1", health.selectedModelVersion)
                    assertEquals(root.toString(), health.modelRepositoryPath)
                    assertTrue(health.hasOpenAiKey)
                    assertTrue(health.hasGroqKey)
                }
            } finally {
                root.toFile().deleteRecursively()
            }
        }

    @Test
    fun explicitBackendsWithoutCredentialsFallBackToEcho() {
        for (backend in PreferredBackend.entries) {
            ChatService(RuntimeConfig(null, null, backend), startMetalAsync = false).use { chat ->
                assertEquals("echo", chat.backendMode())
            }
        }
    }

    @Test
    fun sessionJobsAreReplacedStoppedAndCleared() =
        runBlocking<Unit> {
            ChatService(RuntimeConfig(initialBackend = PreferredBackend.Echo), startMetalAsync = false).use { chat ->
                chat.reply("s", "hello")
                val first = Job()
                val replacement = Job()
                chat.registerJob("s", first)
                chat.registerJob("s", replacement)
                assertTrue(first.isCancelled)
                assertFalse(replacement.isCancelled)
                assertTrue(chat.clearSession("s"))
                assertTrue(replacement.isCancelled)
                val completed = Job()
                chat.registerJob("other", completed)
                completed.complete()
                chat.stopGeneration("other")
                assertFalse(completed.isCancelled)
                chat.reply("close", "hello")
                val onClose = Job()
                chat.registerJob("close", onClose)
                chat.close()
                assertTrue(onClose.isCancelled)
                chat.stopGeneration("missing")
            }
        }

    @Test
    fun startupEchoSkipsNativeLoad() {
        ChatService(RuntimeConfig(initialBackend = PreferredBackend.Echo)).use { chat ->
            assertEquals("skipped", chat.modelLoadProgress().state)
        }
    }
}
