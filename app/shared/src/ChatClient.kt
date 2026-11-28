package org.gsio.kkt

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.http.ContentType
import io.ktor.http.contentType
import io.ktor.serialization.kotlinx.json.json

class ChatClient(
    private val baseUrl: String = "http://localhost:8080",
    private val http: HttpClient = HttpClient {
        install(ContentNegotiation) {
            json()
        }
    },
) {
    suspend fun send(sessionId: String, message: String): String {
        val response = http.post("$baseUrl/chat") {
            contentType(ContentType.Application.Json)
            setBody(ChatRequest(sessionId, message))
        }
        return response.body<ChatResponse>().reply
    }
}
