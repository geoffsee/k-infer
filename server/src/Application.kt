package org.gsio.kkt.server

import io.ktor.http.HttpStatusCode
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.Application
import io.ktor.server.application.ApplicationStopped
import io.ktor.server.application.install
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.ktor.server.plugins.cors.routing.CORS
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import kotlinx.serialization.Serializable
import org.gsio.kkt.ChatRequest
import org.gsio.kkt.ChatResponse

@Serializable
data class ServerHealthResponse(
    val mode: String,
    val tritonApiVersion: String? = null,
    val serverReady: Boolean = true,
    val modelName: String? = null,
    val modelReady: Boolean? = null,
)

fun main() {
    val triton = TritonMetalService.tryCreateFromEnvironment()
    val chat = ChatService(apiKey = System.getenv("OPENAI_API_KEY"), tritonMetal = triton)
    embeddedServer(
        Netty,
        port = 8080,
        host = "0.0.0.0",
        module = { module(chat) },
    ).start(wait = true)
}

fun Application.module(
    chat: ChatService = ChatService(
        apiKey = System.getenv("OPENAI_API_KEY"),
        tritonMetal = TritonMetalService.tryCreateFromEnvironment(),
    ),
) {
    monitor.subscribe(ApplicationStopped) {
        chat.close()
    }
    install(ContentNegotiation) {
        json()
    }
    install(CORS) {
        anyHost()
    }
    routing {
        get("/") {
            call.respondText("Chat server is running. POST /chat to talk.")
        }
        get("/health") {
            val status = chat.tritonMetal?.status()
            call.respond(
                ServerHealthResponse(
                    mode = chat.backendMode(),
                    tritonApiVersion = status?.apiVersion,
                    serverReady = status?.serverReady ?: true,
                    modelName = status?.modelName,
                    modelReady = status?.modelReady,
                )
            )
        }
        post("/chat") {
            val request = call.receive<ChatRequest>()
            if (request.message.isBlank()) {
                call.respond(HttpStatusCode.BadRequest, ChatResponse("Message must not be blank."))
                return@post
            }
            call.respond(ChatResponse(chat.reply(request.sessionId, request.message)))
        }
    }
}
