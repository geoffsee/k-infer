package org.gsio.kkt.runtime

import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.http.HttpHeaders
import io.ktor.http.content.OutgoingContent
import io.ktor.http.headersOf
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatMessage
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

internal fun mockCloud(
    reply: String,
    inspect: (String, String?, String) -> Unit = { _, _, _ -> },
): CloudLlmClient =
    CloudLlmClient(
        HttpClient(
            MockEngine { request ->
                val body = (request.body as OutgoingContent.ByteArrayContent).bytes().decodeToString()
                inspect(request.url.toString(), request.headers[HttpHeaders.Authorization], body)
                respond(reply, headers = headersOf(HttpHeaders.ContentType, "application/json"))
            },
        ) {
            install(ContentNegotiation) { json(Json { ignoreUnknownKeys = true }) }
        },
    )

class CloudLlmClientTest {
    @Test
    fun postsAuthenticatedOrderedMessagesAndTrimsReply() =
        runBlocking<Unit> {
            var requests = 0
            mockCloud("""{"choices":[{"message":{"role":"assistant","content":"  answer  "}}],"extra":true}""") { url, auth, body ->
                requests++
                assertEquals("https://test/v1/chat/completions", url)
                assertEquals("Bearer secret", auth)
                val obj = Json.parseToJsonElement(body).jsonObject
                assertEquals("tiny", obj.getValue("model").jsonPrimitive.content)
                val messages = obj.getValue("messages").jsonArray
                assertEquals(
                    listOf("system", "user", "assistant", "user"),
                    messages.map {
                        it.jsonObject
                            .getValue("role")
                            .jsonPrimitive.content
                    },
                )
                assertEquals(
                    listOf("system", "old", "previous", "new"),
                    messages.map {
                        it.jsonObject
                            .getValue("content")
                            .jsonPrimitive.content
                    },
                )
            }.use { cloud ->
                assertEquals(
                    "answer",
                    cloud.complete(
                        "https://test/v1",
                        "secret",
                        "tiny",
                        "system",
                        listOf("user" to "old", "assistant" to "previous"),
                        "new",
                    ),
                )
            }
            assertEquals(1, requests)
        }

    @Test
    fun missingNullAndBlankRepliesFailActionably() =
        runBlocking<Unit> {
            val replies =
                listOf(
                    "{}",
                    """{"choices":[{}]}""",
                    """{"choices":[{"message":{}}]}""",
                    """{"choices":[{"message":{"content":"  "}}]}""",
                )
            replies.forEach { reply ->
                mockCloud(reply).use { cloud ->
                    val error =
                        assertFailsWith<IllegalStateException> {
                            cloud.complete("https://test", "secret", "tiny", "system", emptyList(), "hi")
                        }
                    assertTrue("empty reply" in error.message.orEmpty())
                }
            }
        }

    @Test
    fun tokenChunksPreserveTextIncludingFinalPartialChunk() =
        runBlocking<Unit> {
            CloudLlmClient().use { cloud ->
                assertEquals(listOf("abc", "def", "g"), cloud.streamTokens("abcdefg", 3).toList())
                assertEquals(emptyList(), cloud.streamTokens("").toList())
                assertEquals(listOf("abcdefghijkl", "m"), cloud.streamTokens("abcdefghijklm").toList())
            }
        }
}

class RemoteOpenAiClientTest {
    @Test
    fun remoteClientResolvesDefaultsPreservesHistoryAndRecordsUsage() =
        runBlocking<Unit> {
            val usages = mutableListOf<Usage>()
            var posted = ""
            val cloud = mockCloud("""{"choices":[{"message":{"content":"reply"}}]}""") { _, _, body -> posted = body }
            RemoteOpenAiClient("https://test", "key", "default", "test", Meter { usages += it }, cloud).use { client ->
                val result =
                    client.complete(
                        OpenAiChatCompletionRequest(
                            model = " ",
                            messages =
                                listOf(
                                    OpenAiChatMessage("system", "custom"),
                                    OpenAiChatMessage("user", "old"),
                                    OpenAiChatMessage("assistant", "prior"),
                                    OpenAiChatMessage("tool", "ignored"),
                                    OpenAiChatMessage("user", "new"),
                                    OpenAiChatMessage("user", null),
                                    OpenAiChatMessage("user", " "),
                                ),
                        ),
                    )
                assertEquals("default", result.model)
                assertEquals(
                    "reply",
                    result.choices
                        .single()
                        .message.content,
                )
                assertTrue(result.id.startsWith("chatcmpl-"))
                assertTrue(result.created > 0)
                val usage = usages.single()
                assertEquals("test", usage.backend)
                assertEquals("default", usage.model)
                assertEquals(result.usage!!.totalTokens, usage.totalTokens)
                assertTrue(usage.latencyMs >= 0)
                val contents =
                    Json
                        .parseToJsonElement(posted)
                        .jsonObject
                        .getValue("messages")
                        .jsonArray
                        .map {
                            it.jsonObject
                                .getValue("content")
                                .jsonPrimitive.content
                        }
                assertEquals(listOf("custom", "old", "prior", "new"), contents)
            }
        }

    @Test
    fun assistantLastHistoryAndExplicitModelArePreserved() =
        runBlocking<Unit> {
            var posted = ""
            mockCloud("""{"choices":[{"message":{"content":"x"}}]}""") { _, _, body -> posted = body }.let { cloud ->
                RemoteOpenAiClient("https://test", "key", "default", "test", Meter.None, cloud).use { client ->
                    val result =
                        client.complete(
                            OpenAiChatCompletionRequest(
                                model = "explicit",
                                messages =
                                    listOf(
                                        OpenAiChatMessage("user", "u"),
                                        OpenAiChatMessage("assistant", "a"),
                                    ),
                            ),
                        )
                    assertEquals("explicit", result.model)
                    val contents =
                        Json
                            .parseToJsonElement(posted)
                            .jsonObject
                            .getValue("messages")
                            .jsonArray
                            .map {
                                it.jsonObject
                                    .getValue("content")
                                    .jsonPrimitive.content
                            }
                    assertEquals(listOf("You are a helpful assistant. Answer concisely.", "u", "a", "u"), contents)
                    assertEquals(1, result.usage!!.completionTokens)
                    assertFailsWith<IllegalArgumentException> { client.complete(OpenAiChatCompletionRequest()) }
                }
            }
            assertEquals(1, estimateTokens(""))
            assertEquals(2, estimateTokens("12345678"))
        }
}

class ClientTest {
    @Test
    fun factoriesAndCustomPortsExposeExpectedBehaviorWithoutNetwork() =
        runBlocking<Unit> {
            (Clients.openAi("key") as AutoCloseable).close()
            (Clients.groq("key") as AutoCloseable).close()
            val request = AnthropicMessagesRequest("tiny", listOf(AnthropicMessage("user", "hello")))
            assertEquals(256, request.maxTokens)
            assertEquals("hello", request.messages.single().content)
            val custom =
                Clients.custom<AnthropicMessagesRequest, AnthropicMessagesResponse> {
                    AnthropicMessagesResponse("id", it.model, it.messages.single().content)
                }
            assertEquals(AnthropicMessagesResponse("id", "tiny", "hello"), custom.complete(request))
            assertTrue(AnthropicMessagesRequest("tiny").messages.isEmpty())
            val error = assertFailsWith<IllegalStateException> { Clients.anthropic("key").complete(request) }
            assertTrue("not implemented" in error.message.orEmpty())
            assertTrue("key length=3" in error.message.orEmpty())
        }
}
