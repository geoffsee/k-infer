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
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class ApplicationTest {

    @Test
    fun testRoot() = testApplication {
        application {
            module(ChatService(apiKey = null, tritonMetal = null))
        }
        val response = client.get("/")
        assertEquals(HttpStatusCode.OK, response.status)
        assertEquals("Chat server is running. POST /chat to talk.", response.bodyAsText())
    }

    @Test
    fun testChatEchoesWithoutApiKey() = testApplication {
        application {
            module(ChatService(apiKey = null, tritonMetal = null))
        }
        val response = chatClient().post("/chat") {
            contentType(ContentType.Application.Json)
            setBody(ChatRequest(sessionId = "s1", message = "hello"))
        }
        assertEquals(HttpStatusCode.OK, response.status)
        assertEquals("""{"reply":"(no OPENAI_API_KEY set) You said: hello"}""", response.bodyAsText())
    }

    @Test
    fun testBlankMessageIsRejected() = testApplication {
        application {
            module(ChatService(apiKey = null, tritonMetal = null))
        }
        val response = chatClient().post("/chat") {
            contentType(ContentType.Application.Json)
            setBody(ChatRequest(sessionId = "s1", message = "   "))
        }
        assertEquals(HttpStatusCode.BadRequest, response.status)
    }

    @Test
    fun testLocalTritonMetalChatInference() = testApplication {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        assertNotNull(triton, "Expected local Triton Metal service + smollm2 model to be available")

        application {
            module(ChatService(apiKey = null, tritonMetal = triton))
        }

        val health = chatClient().get("/health").body<ServerHealthResponse>()
        assertEquals("triton-metal (smollm2)", health.mode)
        assertEquals("1.34", health.tritonApiVersion)
        assertEquals(true, health.serverReady)
        assertEquals(true, health.modelReady)

        val response = chatClient().post("/chat") {
            contentType(ContentType.Application.Json)
            setBody(
                ChatRequest(
                    sessionId = "metal-session",
                    message = "What is the capital of France? Answer in one short sentence.",
                )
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
        assertTrue(detailed.metricsJson.contains("\"ttft_ms\""))
        assertTrue(detailed.metricsJson.contains("\"output_tokens_per_sec\""))
        println("JVM_JNI_STATUS: jniLoaderMs=${triton.jniLoaderMs}, tritonServerNewMs=${triton.tritonServerNewMs}, jniRoundTripMs=${detailed.jniRoundTripMs}, metrics=${detailed.metricsJson}")
    }

    private fun ApplicationTestBuilder.chatClient() = createClient {
        install(ContentNegotiation) {
            json()
        }
    }
}
