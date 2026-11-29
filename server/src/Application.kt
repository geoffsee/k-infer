package org.gsio.kkt.server

import io.ktor.http.ContentType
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
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.delete
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.serialization.json.Json
import org.gsio.kkt.CancelLoadResponse
import org.gsio.kkt.ChatRequest
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.SessionClearResponse
import org.gsio.kkt.StopResponse
import org.gsio.kkt.StreamEvent

fun main() {
    // Start HTTP first; ChatService loads Metal asynchronously and reports progress on /health.
    val chat = ChatService(config = RuntimeConfig())
    embeddedServer(
        Netty,
        port = 8080,
        host = "0.0.0.0",
        module = { module(chat) },
    ).start(wait = true)
}

fun Application.module(
    chat: ChatService = ChatService(config = RuntimeConfig()),
) {
    val json = Json {
        encodeDefaults = true
        ignoreUnknownKeys = true
    }

    monitor.subscribe(ApplicationStopped) {
        chat.close()
    }
    install(ContentNegotiation) {
        json(json)
    }
    install(CORS) {
        anyHost()
    }
    routing {
        get("/") {
            call.respondTextWriter(ContentType.Text.Plain) {
                appendLine("Chat server is running.")
                appendLine("POST /chat or /chat/stream to talk.")
                appendLine("GET  /health for backend status.")
                appendLine("GET  /model/load/stream for model-load progress.")
            }
        }
        get("/health") {
            call.respond(chat.health())
        }
        get("/model/load/stream") {
            call.respondTextWriter(contentType = ContentType.Application.Json) {
                chat.streamModelLoad().collect { progress ->
                    appendLine(json.encodeToString(ModelLoadProgress.serializer(), progress))
                    flush()
                }
            }
        }
        post("/model/load/cancel") {
            val progress = chat.cancelMetalLoad()
            call.respond(
                CancelLoadResponse(
                    cancelled = progress.state == "cancelled",
                    modelLoad = progress,
                ),
            )
        }
        post("/settings") {
            val request = call.receive<RuntimeSettingsRequest>()
            call.respond(chat.applySettings(request))
        }
        delete("/sessions/{id}") {
            val id = call.parameters["id"] ?: return@delete call.respond(HttpStatusCode.BadRequest)
            call.respond(SessionClearResponse(cleared = chat.clearSession(id), sessionId = id))
        }
        post("/sessions/{id}/stop") {
            val id = call.parameters["id"] ?: return@post call.respond(HttpStatusCode.BadRequest)
            chat.stopGeneration(id)
            call.respond(StopResponse(stopped = true, sessionId = id))
        }
        post("/chat") {
            val request = call.receive<ChatRequest>()
            if (request.message.isBlank()) {
                call.respond(HttpStatusCode.BadRequest, ChatResponse("Message must not be blank."))
                return@post
            }
            try {
                call.respond(chat.reply(request.sessionId, request.message))
            } catch (error: Exception) {
                call.respond(
                    HttpStatusCode.BadRequest,
                    ChatResponse(reply = error.message ?: "Chat failed"),
                )
            }
        }
        post("/chat/stream") {
            val request = call.receive<ChatRequest>()
            if (request.message.isBlank()) {
                call.respond(
                    HttpStatusCode.BadRequest,
                    StreamEvent(type = "error", message = "Message must not be blank."),
                )
                return@post
            }
            call.respondTextWriter(contentType = ContentType.Application.Json) {
                coroutineScope {
                    val job = launch {
                        chat.streamReply(request.sessionId, request.message).collect { event ->
                            appendLine(json.encodeToString(StreamEvent.serializer(), event))
                            flush()
                        }
                    }
                    chat.registerJob(request.sessionId, job)
                    job.join()
                }
            }
        }
    }
}
