package org.gsio.kkt.server

import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.Route
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import org.gsio.kkt.OpenAiErrorBody
import org.gsio.kkt.OpenAiErrorResponse
import org.gsio.kkt.OpenAiResponsesRequest
import org.gsio.kkt.runtime.OpenAiCompatService

internal fun Route.installResponseRoutes(openAi: OpenAiCompatService) {
    post("/responses") {
        call.respondOpenAiErrors("responses failed") {
            val request = call.receive<OpenAiResponsesRequest>()
            if (request.stream) {
                call.respondTextWriter(contentType = ContentType.Text.EventStream) {
                    openAi.streamResponse(request).collect { block ->
                        append(block)
                        flush()
                    }
                }
            } else {
                call.respond(openAi.createResponse(request))
            }
        }
    }
    get("/responses/{id}") {
        val id =
            call.parameters["id"]
                ?: return@get call.respond(
                    HttpStatusCode.BadRequest,
                    OpenAiErrorResponse(OpenAiErrorBody("Missing response id")),
                )
        val found = openAi.getResponse(id)
        if (found == null) {
            call.respond(
                HttpStatusCode.NotFound,
                OpenAiErrorResponse(
                    OpenAiErrorBody(
                        message = "Response `$id` not found",
                        code = "response_not_found",
                    ),
                ),
            )
        } else {
            call.respond(found)
        }
    }
}
