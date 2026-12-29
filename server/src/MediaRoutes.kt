package org.gsio.kkt.server

import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.routing.Route
import io.ktor.server.routing.post
import org.gsio.kkt.OpenAiEmbeddingsRequest
import org.gsio.kkt.OpenAiImagesRequest
import org.gsio.kkt.OpenAiRerankRequest
import org.gsio.kkt.runtime.OpenAiCompatService

internal fun Route.installEmbeddingAndImageRoutes(openAi: OpenAiCompatService) {
    post("/embeddings") {
        call.respondOpenAiErrors("embeddings failed") {
            val request = call.receive<OpenAiEmbeddingsRequest>()
            call.respond(openAi.embeddings(request))
        }
    }
    post("/rerank") {
        call.respondOpenAiErrors("rerank failed") {
            val request = call.receive<OpenAiRerankRequest>()
            call.respond(openAi.rerank(request))
        }
    }
    post("/images/generations") {
        call.respondOpenAiErrors("images.generations failed") {
            val request = call.receive<OpenAiImagesRequest>()
            call.respond(openAi.images(request))
        }
    }
}
