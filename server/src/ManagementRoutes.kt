package org.gsio.kkt.server

import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.Route
import io.ktor.server.routing.delete
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import kotlinx.serialization.json.Json
import org.gsio.kkt.CancelLoadResponse
import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.SessionClearResponse
import org.gsio.kkt.StopResponse
import org.gsio.kkt.runtime.ChatService

internal fun Route.installManagementRoutes(
    chat: ChatService,
    json: Json,
) {
    get("/") {
        call.respondTextWriter(ContentType.Text.Plain) {
            appendLine("Chat server is running.")
            appendLine("POST /chat or /chat/stream to talk.")
            appendLine("GET  /health for backend status.")
            appendLine("GET  /model/load/stream for model-load progress.")
            appendLine("OpenAI-compatible: /v1/models, /v1/chat/completions, /v1/responses,")
            appendLine("  /v1/embeddings, /v1/rerank, /v1/images/generations (no Realtime).")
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
}
