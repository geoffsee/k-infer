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
import org.gsio.kkt.ChatRequest
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ServerHealthResponse
import kotlin.test.Test
import kotlin.test.assertEquals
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
                    tritonMetal = triton,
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
        tritonMetal = null,
    )

    private fun ApplicationTestBuilder.chatClient() = createClient {
        install(ContentNegotiation) {
            json()
        }
    }
}
