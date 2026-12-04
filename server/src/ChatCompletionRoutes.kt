package org.gsio.kkt.server

import io.ktor.http.ContentType
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.Route
import io.ktor.server.routing.post
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.runtime.OpenAiCompatService

internal fun Route.installChatCompletionRoute(openAi: OpenAiCompatService) {
    post("/chat/completions") {
        call.respondOpenAiErrors("chat.completions failed") {
            val request = call.receive<OpenAiChatCompletionRequest>()
            if (request.stream) {
                call.respondTextWriter(contentType = ContentType.Text.EventStream) {
                    openAi.streamChatCompletion(request).collect { line ->
                        append("data: ")
                        append(line)
                        append("\n\n")
                        flush()
                    }
                }
            } else {
                call.respond(openAi.chatCompletion(request))
            }
        }
    }
}
