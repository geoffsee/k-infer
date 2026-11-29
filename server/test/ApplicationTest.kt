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
import org.gsio.kkt.CancelLoadResponse
import org.gsio.kkt.ChatRequest
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.ServerHealthResponse
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class ApplicationTest {

    @Test
    fun testRoot() = testApplication {
        application {
            module(echoService())
        }
        val response = client.get("/")
        assertEquals(HttpStatusCode.OK, response.status)
        assertTrue(response.bodyAsText().contains("Chat server is running."))
    }

    @Test
    fun testChatEchoesWithoutApiKey() = testApplication {
        application {
            module(echoService())
        }
        val response = chatClient().post("/chat") {
            contentType(ContentType.Application.Json)
            setBody(ChatRequest(sessionId = "s1", message = "hello"))
        }
        assertEquals(HttpStatusCode.OK, response.status)
        val body = response.body<ChatResponse>()
        assertEquals("(echo) You said: hello", body.reply)
        assertEquals("echo", body.mode)
    }

    @Test
    fun testBlankMessageIsRejected() = testApplication {
        application {
            module(echoService())
        }
        val response = chatClient().post("/chat") {
            contentType(ContentType.Application.Json)
            setBody(ChatRequest(sessionId = "s1", message = "   "))
        }
        assertEquals(HttpStatusCode.BadRequest, response.status)
    }

    @Test
    fun testHealthReportsHints() = testApplication {
        application {
            module(echoService())
        }
        val health = chatClient().get("/health").body<ServerHealthResponse>()
        assertEquals("echo", health.mode)
        assertTrue(health.setupHints.isNotEmpty())
        assertNotNull(health.modelLoad)
        assertEquals("idle", health.modelLoad!!.state)
    }

    @Test
    fun testModelLoadStreamEmitsTerminalForEcho() = testApplication {
        application {
            module(echoService())
        }
        val response = client.get("/model/load/stream")
        assertEquals(HttpStatusCode.OK, response.status)
        val lines = response.bodyAsText().lines().filter { it.isNotBlank() }
        assertTrue(lines.isNotEmpty())
        val progress = Json { ignoreUnknownKeys = true }
            .decodeFromString(ModelLoadProgress.serializer(), lines.first())
        assertEquals("idle", progress.state)
    }

    @Test
    fun testCancelLoadWhenIdleIsNoOp() = testApplication {
        application {
            module(echoService())
        }
        val response = chatClient().post("/model/load/cancel")
        assertEquals(HttpStatusCode.OK, response.status)
        val body = response.body<CancelLoadResponse>()
        assertFalse(body.cancelled)
        assertEquals("idle", body.modelLoad.state)
    }

    @Test
    fun testHealthReportsReadyModelLoad() = testApplication {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) {
            println("SKIP model-load health: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
            return@testApplication
        }
        application {
            module(
                ChatService(
                    config = RuntimeConfig(
                        initialOpenAiKey = null,
                        initialGroqKey = null,
                        initialBackend = PreferredBackend.Auto,
                        initialModelName = triton.modelName,
                        initialModelRepositoryPath = triton.repositoryPath,
                    ),
                    initialTritonMetal = triton,
                    startMetalAsync = false,
                ),
            )
        }
        val health = chatClient().get("/health").body<ServerHealthResponse>()
        assertEquals("ready", health.modelLoad?.state)
        assertEquals(100, health.modelLoad?.percent)
        assertEquals(triton.modelName, health.modelLoad?.modelName)
    }

    @Test
    fun testLocalTritonMetalChatInference() = testApplication {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) {
            println("SKIP metal inference: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
            return@testApplication
        }

        application {
            module(
                ChatService(
                    config = RuntimeConfig(
                        initialOpenAiKey = null,
                        initialGroqKey = null,
                        initialBackend = PreferredBackend.Auto,
                        initialModelName = triton.modelName,
                        initialModelRepositoryPath = triton.repositoryPath,
                    ),
                    initialTritonMetal = triton,
                    startMetalAsync = false,
                ),
            )
        }

        val health = chatClient().get("/health").body<ServerHealthResponse>()
        assertEquals("triton-metal (${triton.modelName})", health.mode)
        assertEquals("1.34", health.tritonApiVersion)
        assertEquals(true, health.serverReady)
        assertEquals(true, health.modelReady)

        val response = chatClient().post("/chat") {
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

        val detailed = triton.generateWithMetrics(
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

    private fun echoService() = ChatService(
        config = RuntimeConfig(
            initialOpenAiKey = null,
            initialGroqKey = null,
            initialBackend = PreferredBackend.Echo,
        ),
        initialTritonMetal = null,
        startMetalAsync = false,
    )

    private fun ApplicationTestBuilder.chatClient() = createClient {
        install(ContentNegotiation) {
            json()
        }
    }
}
