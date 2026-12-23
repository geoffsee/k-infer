package org.gsio.kkt

import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.HttpRequestData
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import io.ktor.serialization.kotlinx.json.json
import kotlinx.serialization.json.Json
import java.util.concurrent.CopyOnWriteArrayList

internal class MockChat : AutoCloseable {
    val requests = CopyOnWriteArrayList<HttpRequestData>()
    var health = ServerHealthResponse(mode = "echo")
    var chatStream = "\n{\"type\":\"token\",\"text\":\"Hello\"}\n{\"type\":\"done\"}\n"
    var loadStream = "\n{\"state\":\"ready\"}\n"
    var failingPaths = setOf<String>()
    private val json = Json { encodeDefaults = true }
    private val engine =
        MockEngine { request ->
            requests.add(request)
            val path = request.url.encodedPath
            check(path !in failingPaths) { "Mock connection failure" }
            val body =
                when (path) {
                    "/health" -> {
                        json.encodeToString(ServerHealthResponse.serializer(), health)
                    }

                    "/v1/models" -> {
                        """{"data":[{"id":"published@v1","capability":"unknown"},{"id":"raw","capability":"snapshot"}]}"""
                    }

                    "/v1/chat/completions" -> {
                        """{"id":"r","created":1,"model":"gx","choices":[{"message":{"role":"assistant","content":"Custom"}}]}"""
                    }

                    "/chat/stream" -> {
                        chatStream
                    }

                    "/model/load/stream" -> {
                        loadStream
                    }

                    "/chat" -> {
                        "{\"reply\":\"Hello\",\"mode\":\"echo\"}"
                    }

                    "/settings" -> {
                        """{
                "mode":"echo","preferredBackend":"echo","selectedModel":null,
                "modelRepositoryPath":null,"availableModels":[],"hasOpenAiKey":false,"hasGroqKey":false
            }"""
                    }

                    "/model/load/cancel" -> {
                        "{\"cancelled\":true,\"modelLoad\":{\"state\":\"cancelled\"}}"
                    }

                    else -> {
                        "{\"cleared\":true,\"sessionId\":\"session\"}"
                    }
                }
            respond(body, HttpStatusCode.OK, headersOf(HttpHeaders.ContentType, "application/json"))
        }
    private val http =
        HttpClient(engine) {
            install(ContentNegotiation) { json(Json { ignoreUnknownKeys = true }) }
        }
    val client = ChatClient("http://mock", http)

    override fun close() {
        http.close()
    }
}
