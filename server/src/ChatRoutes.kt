package org.gsio.kkt.server

import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.Route
import io.ktor.server.routing.post
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.serialization.json.Json
import org.gsio.kkt.ChatRequest
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.StreamEvent
import org.gsio.kkt.runtime.ChatService

internal fun Route.installChatRoutes(
    chat: ChatService,
    json: Json,
) {
    post("/chat") {
        val request = call.receive<ChatRequest>()
        val error = request.parameters?.validationError() ?: "Message must not be blank.".takeIf { request.message.isBlank() }
        if (error != null) {
            call.respond(HttpStatusCode.BadRequest, ChatResponse(error))
            return@post
        }
        // This HTTP boundary deliberately converts any backend failure to the existing 400 response.
        @Suppress("TooGenericExceptionCaught")
        try {
            call.respond(chat.reply(request.sessionId, request.message, request.parameters))
        } catch (error: Exception) {
            call.respond(
                HttpStatusCode.BadRequest,
                ChatResponse(reply = error.message ?: "Chat failed"),
            )
        }
    }
    post("/chat/stream") {
        val request = call.receive<ChatRequest>()
        val error = request.parameters?.validationError() ?: "Message must not be blank.".takeIf { request.message.isBlank() }
        if (error != null) {
            call.respond(
                HttpStatusCode.BadRequest,
                StreamEvent(type = "error", message = error),
            )
            return@post
        }
        call.respondTextWriter(contentType = ContentType.Application.Json) {
            coroutineScope {
                val job =
                    launch {
                        chat.streamReply(request.sessionId, request.message, request.parameters).collect { event ->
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
