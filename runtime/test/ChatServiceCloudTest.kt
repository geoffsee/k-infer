package org.gsio.kkt.runtime

import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.http.Headers
import io.ktor.http.HttpHeaders
import io.ktor.http.content.TextContent
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.ChatParameters
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ChatServiceCloudTest {
    @Test
    fun providersReceiveMessagesCredentialsAndSessionHistory() =
        runBlocking<Unit> {
            for (backend in listOf(PreferredBackend.OpenAI, PreferredBackend.Groq)) {
                val bodies = mutableListOf<String>()
                val usage = mutableListOf<Usage>()
                val cloud = jsonCloud(recordingEngine(backend, bodies))
                ChatService(
                    RuntimeConfig("open-key", "groq-key", backend),
                    cloud = cloud,
                    meter = Meter { usage.add(it) },
                    startMetalAsync = false,
                ).use { chat ->
                    assertEquals(backend.wireName(), chat.backendMode())
                    val response =
                        chat.generateFromMessages(
                            listOf(
                                "system" to "custom",
                                "user" to "old",
                                "assistant" to "prior",
                                "user" to "new",
                            ),
                        )
                    assertEquals("answer", response.reply)
                    val stateless = Json.parseToJsonElement(bodies.first()).jsonObject
                    val expectedModel = if (backend == PreferredBackend.OpenAI) "gpt-4o-mini" else "llama-3.1-8b-instant"
                    assertEquals(expectedModel, stateless["model"]!!.jsonPrimitive.content)
                    assertEquals(
                        listOf("custom", "old", "prior", "new"),
                        stateless["messages"]!!.jsonArray.map {
                            it.jsonObject["content"]!!.jsonPrimitive.content
                        },
                    )
                    chat.reply("session", "first", ChatParameters(temperature = 0.2))
                    assertEquals(
                        "0.2",
                        Json
                            .parseToJsonElement(bodies.last())
                            .jsonObject["temperature"]!!
                            .jsonPrimitive.content,
                    )
                    val params = ChatParameters(maxTokens = 512, temperature = 0.7, systemPrompt = "custom prompt")
                    val events = chat.streamReply("session", "second", params).toList()
                    val sent = Json.parseToJsonElement(bodies.last()).jsonObject
                    assertEquals("512", sent["max_tokens"]!!.jsonPrimitive.content)
                    assertEquals("0.7", sent["temperature"]!!.jsonPrimitive.content)
                    assertEquals(expectedModel, events.first().modelName)
                    assertEquals("done", events.last().type)
                    assertEquals("answer", events.filter { it.type == "token" }.joinToString("") { it.text.orEmpty() })
                    val last = Json.parseToJsonElement(bodies.last()).jsonObject["messages"]!!.jsonArray
                    assertEquals(
                        listOf("custom prompt", "first", "answer", "second"),
                        last.map { it.jsonObject["content"]!!.jsonPrimitive.content },
                    )
                    assertEquals(3, usage.size)
                    assertTrue(usage.all { it.backend == backend.wireName() && it.totalTokens > 0 })
                }
            }
        }

    @Test
    fun providerFailuresBecomeStreamErrorsAndReplyThrows() =
        runBlocking<Unit> {
            val engine = MockEngine { error("fake provider failed") }
            ChatService(
                RuntimeConfig("fake-key", null, PreferredBackend.OpenAI),
                cloud = jsonCloud(engine),
                startMetalAsync = false,
            ).use { chat ->
                val events = chat.streamReply("s", "hello").toList()
                assertEquals(listOf("status", "error"), events.map { it.type })
                assertTrue(
                    events
                        .last()
                        .message
                        .orEmpty()
                        .contains("fake provider failed"),
                )
                assertFalse(chat.clearSession("unknown"))
                assertFailsWith<IllegalStateException> { chat.reply("s", "hello") }
            }
            Unit
        }

    @Test
    fun providerCancellationBecomesStoppedEventWithoutUsage() =
        runBlocking<Unit> {
            var recorded = false
            val engine = MockEngine { throw CancellationException("fake cancellation") }
            ChatService(
                RuntimeConfig(null, "fake-key", PreferredBackend.Groq),
                cloud = jsonCloud(engine),
                meter = Meter { recorded = true },
                startMetalAsync = false,
            ).use { chat ->
                val events = chat.streamReply("s", "hello").toList()
                assertEquals("Generation stopped.", events.last().message)
                assertEquals("error", events.last().type)
                assertFalse(recorded)
            }
        }

    @Test
    fun autoPrefersOpenAiOverGroqAndExplicitEchoIgnoresKeys() {
        ChatService(RuntimeConfig("open-key", "groq-key", PreferredBackend.Auto), startMetalAsync = false).use {
            assertEquals("openai", it.backendMode())
        }
        ChatService(RuntimeConfig(null, "groq-key", PreferredBackend.Auto), startMetalAsync = false).use {
            assertEquals("groq", it.backendMode())
        }
        ChatService(RuntimeConfig("open-key", "groq-key", PreferredBackend.Echo), startMetalAsync = false).use {
            assertEquals("echo", it.backendMode())
        }
    }
}

private fun jsonCloud(engine: MockEngine): CloudLlmClient =
    CloudLlmClient(HttpClient(engine) { install(ContentNegotiation) { json(Json { ignoreUnknownKeys = true }) } })

private fun recordingEngine(
    backend: PreferredBackend,
    bodies: MutableList<String>,
): MockEngine =
    MockEngine { request ->
        val openAi = backend == PreferredBackend.OpenAI
        assertEquals(if (openAi) "api.openai.com" else "api.groq.com", request.url.host)
        assertEquals(if (openAi) "/v1/chat/completions" else "/openai/v1/chat/completions", request.url.encodedPath)
        assertEquals(if (openAi) "Bearer open-key" else "Bearer groq-key", request.headers[HttpHeaders.Authorization])
        bodies.add((request.body as TextContent).text)
        respond(
            """{"choices":[{"message":{"content":" answer "}}]}""",
            headers = Headers.build { append(HttpHeaders.ContentType, "application/json") },
        )
    }
