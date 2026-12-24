package org.gsio.kkt.gateway

import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlin.test.Test
import kotlin.test.assertEquals

class GatewayClientTest {
    @Test
    fun completesChatWithBearerAuth() =
        runBlocking<Unit> {
            val engine =
                MockEngine { request ->
                    assertEquals("/ai/v1/chat/completions", request.url.encodedPath)
                    assertEquals("Bearer test-key", request.headers[HttpHeaders.Authorization])
                    respond(
                        """{"choices":[{"message":{"content":"hi"}}]}""",
                        HttpStatusCode.OK,
                        headersOf(HttpHeaders.ContentType, "application/json"),
                    )
                }
            val http = HttpClient(engine) { install(ContentNegotiation) { json(Json { ignoreUnknownKeys = true }) } }
            val client = GatewayClient("http://localhost:8080/", "test-key", client = http)

            assertEquals("hi", client.completeChat("text-medium", listOf(OpenAiMessage("user", "hello"))))
            client.close()
        }
}
