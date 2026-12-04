package org.gsio.kkt.server

import io.ktor.http.HttpStatusCode
import io.ktor.server.response.respond
import io.ktor.server.routing.Route
import io.ktor.server.routing.get
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.gsio.kkt.OpenAiErrorBody
import org.gsio.kkt.OpenAiErrorResponse
import org.gsio.kkt.runtime.OpenAiCompatService

internal fun Route.installModelRoutes(openAi: OpenAiCompatService) {
    get("/models") {
        call.respond(withContext(Dispatchers.IO) { openAi.listModels() })
    }
    get("/models/{id...}") {
        val id =
            call.parameters.getAll("id")?.joinToString("/")
                ?: return@get call.respond(
                    HttpStatusCode.BadRequest,
                    OpenAiErrorResponse(OpenAiErrorBody("Missing model id")),
                )
        val model = withContext(Dispatchers.IO) { openAi.getModel(id) }
        if (model == null) {
            call.respond(
                HttpStatusCode.NotFound,
                OpenAiErrorResponse(
                    OpenAiErrorBody(
                        message = "Model `$id` not found",
                        type = "invalid_request_error",
                        code = "model_not_found",
                    ),
                ),
            )
        } else {
            call.respond(model)
        }
    }
}
