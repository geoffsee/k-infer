package org.gsio.kkt.server

import io.ktor.client.call.body
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.get
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.testing.ApplicationTestBuilder
import io.ktor.server.testing.testApplication
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive
import org.gsio.kkt.CancelLoadResponse
import org.gsio.kkt.ChatParameters
import org.gsio.kkt.ChatRequest
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse
import org.gsio.kkt.OpenAiChatMessage
import org.gsio.kkt.OpenAiEmbeddingsRequest
import org.gsio.kkt.OpenAiErrorResponse
import org.gsio.kkt.OpenAiImagesRequest
import org.gsio.kkt.OpenAiModelList
import org.gsio.kkt.OpenAiResponseObject
import org.gsio.kkt.OpenAiResponsesRequest
import org.gsio.kkt.ServerHealthResponse
import org.gsio.kkt.runtime.TritonMetalService
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class ApplicationTest {
    @Test
    fun testRoot() =
        testApplication {
            application {
                module(echoRuntime())
            }
            val response = client.get("/")
            assertEquals(HttpStatusCode.OK, response.status)
            assertTrue(response.bodyAsText().contains("Chat server is running."))
        }

    @Test
    fun testChatEchoesWithoutApiKey() =
        testApplication {
            application {
                module(echoRuntime())
            }
            val response =
                chatClient().post("/chat") {
                    contentType(ContentType.Application.Json)
                    setBody(ChatRequest(sessionId = "s1", message = "hello"))
                }
            assertEquals(HttpStatusCode.OK, response.status)
            val body = response.body<ChatResponse>()
            assertEquals("(echo) You said: hello", body.reply)
            assertEquals("echo", body.mode)
        }

    @Test
    fun invalidGenerationOptionsAreRejectedBeforeStreaming() =
        testApplication {
            application { module(echoRuntime()) }
            val http = chatClient()
            assertTrue(http.get("/health").body<ServerHealthResponse>().supportsChatParameters)
            for (path in listOf("/chat", "/chat/stream")) {
                for (options in listOf(ChatParameters(maxTokens = 0), ChatParameters(temperature = 2.1))) {
                    val response =
                        http.post(path) {
                            contentType(ContentType.Application.Json)
                            setBody(ChatRequest("s", "hello", options))
                        }
                    assertEquals(HttpStatusCode.BadRequest, response.status)
                }
            }
        }

    @Test
    fun testBlankMessageIsRejected() =
        testApplication {
            application {
                module(echoRuntime())
            }
            val response =
                chatClient().post("/chat") {
                    contentType(ContentType.Application.Json)
                    setBody(ChatRequest(sessionId = "s1", message = "   "))
                }
            assertEquals(HttpStatusCode.BadRequest, response.status)
        }

    @Test
    fun testHealthReportsHints() =
        testApplication {
            application {
                module(echoRuntime())
            }
            val health = chatClient().get("/health").body<ServerHealthResponse>()
            assertEquals("echo", health.mode)
            assertTrue(health.setupHints.isNotEmpty())
            assertNotNull(health.modelLoad)
            assertEquals("idle", health.modelLoad!!.state)
        }

    @Test
    fun testModelLoadStreamEmitsTerminalForEcho() =
        testApplication {
            application {
                module(echoRuntime())
            }
            val response = client.get("/model/load/stream")
            assertEquals(HttpStatusCode.OK, response.status)
            val lines = response.bodyAsText().lines().filter { it.isNotBlank() }
            assertTrue(lines.isNotEmpty())
            val progress =
                Json { ignoreUnknownKeys = true }
                    .decodeFromString(ModelLoadProgress.serializer(), lines.first())
            assertEquals("idle", progress.state)
        }

    @Test
    fun testCancelLoadWhenIdleIsNoOp() =
        testApplication {
            application {
                module(echoRuntime())
            }
            val response = chatClient().post("/model/load/cancel")
            assertEquals(HttpStatusCode.OK, response.status)
            val body = response.body<CancelLoadResponse>()
            assertFalse(body.cancelled)
            assertEquals("idle", body.modelLoad.state)
        }

    @Test
    fun testHealthReportsReadyModelLoad() {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) {
            println("SKIP model-load health: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
            return
        }
        testApplication {
            application {
                module(metalRuntime(triton))
            }
            val health = chatClient().get("/health").body<ServerHealthResponse>()
            assertEquals("ready", health.modelLoad?.state)
            assertEquals(100, health.modelLoad?.percent)
            assertEquals(triton.modelName, health.modelLoad?.modelName)
        }
    }

    @Test
    fun testLocalTritonMetalChatInference() {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) {
            println("SKIP metal inference: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
            return
        }
        testApplication {
            application {
                module(metalRuntime(triton))
            }

            val health = chatClient().get("/health").body<ServerHealthResponse>()
            assertEquals("triton-metal (${triton.modelName})", health.mode)
            assertEquals("1.34", health.tritonApiVersion)
            assertEquals(true, health.serverReady)
            assertEquals(true, health.modelReady)

            val response =
                chatClient().post("/chat") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        ChatRequest(
                            sessionId = "metal-session",
                            message = "What is the capital of France? Answer in one short sentence.",
                        ),
                    )
                }
            assertEquals(HttpStatusCode.OK, response.status)
            val chatResponse = response.body<ChatResponse>()
            assertTrue(
                chatResponse.reply.contains("Paris", ignoreCase = true),
                "Expected Metal model reply to mention Paris, got: ${chatResponse.reply}",
            )

            val detailed =
                triton.generateWithMetrics(
                    promptOrChatMl = "What is the capital of France? Answer in one short sentence.",
                    maxTokens = 32,
                    temperature = 0.0f,
                    includeMetrics = true,
                )
            assertNotNull(detailed.metricsJson)
            assertTrue(detailed.metricsJson!!.contains("\"ttft_ms\""))
            assertTrue(detailed.metricsJson!!.contains("\"output_tokens_per_sec\""))
            println(
                "JVM_JNI_STATUS: jniLoaderMs=${triton.jniLoaderMs}, tritonServerNewMs=${triton.tritonServerNewMs}, " +
                    "jniRoundTripMs=${detailed.jniRoundTripMs}, metrics=${detailed.metricsJson}",
            )
        }
    }

    @Test
    fun testOpenAiListModelsEcho() =
        testApplication {
            application { module(echoRuntime()) }
            val response = chatClient().get("/v1/models")
            assertEquals(HttpStatusCode.OK, response.status)
            val body = response.body<OpenAiModelList>()
            assertTrue(body.data.any { it.id == "echo" && it.capability == "chat" })
        }

    @Test
    fun testOpenAiChatCompletionsEcho() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                chatClient().post("/v1/chat/completions") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        OpenAiChatCompletionRequest(
                            model = "echo",
                            messages = listOf(OpenAiChatMessage(role = "user", content = "hello")),
                        ),
                    )
                }
            assertEquals(HttpStatusCode.OK, response.status)
            val body = response.body<OpenAiChatCompletionResponse>()
            assertEquals(
                "(echo) You said: hello",
                body.choices
                    .first()
                    .message.content,
            )
            assertEquals("chat.completion", body.`object`)
            assertNotNull(body.usage)
        }

    @Test
    fun testOpenAiChatCompletionsStreamEcho() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                client.post("/v1/chat/completions") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        """{"model":"echo","stream":true,"messages":[{"role":"user","content":"hi"}]}""",
                    )
                }
            assertEquals(HttpStatusCode.OK, response.status)
            val text = response.bodyAsText()
            assertTrue(text.contains("data: "))
            assertTrue(text.contains("[DONE]"))
            assertTrue(text.contains("chat.completion.chunk") || text.contains("\"delta\""))
        }

    @Test
    fun testOpenAiResponsesEcho() =
        testApplication {
            application { module(echoRuntime()) }
            val create =
                chatClient().post("/v1/responses") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        OpenAiResponsesRequest(
                            model = "echo",
                            input = JsonPrimitive("ping"),
                        ),
                    )
                }
            assertEquals(HttpStatusCode.OK, create.status)
            val body = create.body<OpenAiResponseObject>()
            assertEquals("completed", body.status)
            assertTrue(
                body.output
                    .first()
                    .content
                    .first()
                    .text
                    .contains("ping"),
            )

            val fetched = chatClient().get("/v1/responses/${body.id}")
            assertEquals(HttpStatusCode.OK, fetched.status)
            assertEquals(body.id, fetched.body<OpenAiResponseObject>().id)
        }

    @Test
    fun testOpenAiEmbeddingsWithoutMetalReturns501() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                chatClient().post("/v1/embeddings") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        OpenAiEmbeddingsRequest(
                            model = "echo",
                            input = JsonPrimitive("hello"),
                        ),
                    )
                }
            assertEquals(HttpStatusCode.NotImplemented, response.status)
            val err = response.body<OpenAiErrorResponse>()
            assertEquals("embeddings_unavailable", err.error.code)
        }

    @Test
    fun testOpenAiImagesWithoutMetalReturns501() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                chatClient().post("/v1/images/generations") {
                    contentType(ContentType.Application.Json)
                    setBody(OpenAiImagesRequest(prompt = "a red cube", size = "256x256"))
                }
            assertEquals(HttpStatusCode.NotImplemented, response.status)
            val err = response.body<OpenAiErrorResponse>()
            assertEquals("images_unavailable", err.error.code)
        }

    @Test
    fun testOpenAiMetalChatCompletions() {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) {
            println("SKIP openai metal chat: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
            return
        }
        testApplication {
            application {
                module(metalRuntime(triton))
            }
            val response =
                chatClient().post("/v1/chat/completions") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        OpenAiChatCompletionRequest(
                            model = triton.modelName,
                            messages =
                                listOf(
                                    OpenAiChatMessage(
                                        role = "user",
                                        content = "What is the capital of France? Answer in one short sentence.",
                                    ),
                                ),
                            maxTokens = 32,
                            temperature = 0.0,
                        ),
                    )
                }
            assertEquals(HttpStatusCode.OK, response.status)
            val body = response.body<OpenAiChatCompletionResponse>()
            assertTrue(
                body.choices
                    .first()
                    .message.content
                    .orEmpty()
                    .contains("Paris", ignoreCase = true),
                "Expected Paris in OpenAI chat reply, got: ${body.choices.first().message.content}",
            )
        }
    }

    @Test
    fun testOpenAiMetalEmbeddings() {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) {
            println("SKIP openai metal embeddings: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
            return
        }
        testApplication {
            application {
                module(metalRuntime(triton))
            }
            val response =
                chatClient().post("/v1/embeddings") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        OpenAiEmbeddingsRequest(
                            model = triton.modelName,
                            input = JsonPrimitive("hello world"),
                        ),
                    )
                }
            if (response.status == HttpStatusCode.NotImplemented) {
                println(
                    "SKIP openai metal embeddings: model config lacks EMBEDDING output " +
                        "(add TYPE_FP32 EMBEDDING or parameters.task=embed). status=${response.status}",
                )
                return@testApplication
            }
            assertEquals(HttpStatusCode.OK, response.status)
            val body = response.body<org.gsio.kkt.OpenAiEmbeddingsResponse>()
            assertTrue(
                body.data
                    .first()
                    .embedding
                    .isNotEmpty(),
            )
        }
    }

    @Test
    fun testOpenAiMetalImages() {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) {
            println("SKIP openai metal images: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
            return
        }
        testApplication {
            application {
                module(metalRuntime(triton))
            }
            val response =
                chatClient().post("/v1/images/generations") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        OpenAiImagesRequest(
                            model = triton.modelName,
                            prompt = "a blue square",
                            size = "128x128",
                        ),
                    )
                }
            if (response.status == HttpStatusCode.NotImplemented) {
                println(
                    "SKIP openai metal images: need parameters.task=image model. status=${response.status}",
                )
                return@testApplication
            }
            assertEquals(HttpStatusCode.OK, response.status)
            val body = response.body<org.gsio.kkt.OpenAiImagesResponse>()
            assertNotNull(body.data.first().b64Json)
            assertTrue(
                body.data
                    .first()
                    .b64Json!!
                    .isNotEmpty(),
            )
        }
    }

    private fun ApplicationTestBuilder.chatClient() =
        createClient {
            install(ContentNegotiation) {
                json()
            }
        }
}
