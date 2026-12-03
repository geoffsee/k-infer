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
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.serialization.json.Json
import org.gsio.kkt.CancelLoadResponse
import org.gsio.kkt.ChatRequest
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiEmbeddingsRequest
import org.gsio.kkt.OpenAiErrorBody
import org.gsio.kkt.OpenAiErrorResponse
import org.gsio.kkt.OpenAiImagesRequest
import org.gsio.kkt.OpenAiResponsesRequest
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.SessionClearResponse
import org.gsio.kkt.StopResponse
import org.gsio.kkt.StreamEvent
import org.gsio.kkt.runtime.ChatService
import org.gsio.kkt.runtime.KInferConfig
import org.gsio.kkt.runtime.KInferRuntime
import org.gsio.kkt.runtime.Meter
import org.gsio.kkt.runtime.OpenAiCompatException
import org.gsio.kkt.runtime.OpenAiCompatService
import org.gsio.kkt.runtime.PreferredBackend
import org.gsio.kkt.runtime.TritonMetalService

fun main() {
    val runtime = KInferRuntime.start(config = KInferConfig.fromEnv())
    embeddedServer(
        Netty,
        port = 8080,
        host = "0.0.0.0",
        module = { module(runtime) },
    ).start(wait = true)
}

fun Application.module(
    runtime: KInferRuntime =
        KInferRuntime.start(
            config = KInferConfig(backend = PreferredBackend.Echo),
            startMetalAsync = false,
        ),
) {
    module(runtime.chat, runtime.openAiCompat(), onClose = { runtime.close() })
}

fun Application.module(
    chat: ChatService,
    openAi: OpenAiCompatService = OpenAiCompatService(chat),
    onClose: () -> Unit = { chat.close() },
) {
    val json =
        Json {
            encodeDefaults = true
            ignoreUnknownKeys = true
        }

    monitor.subscribe(ApplicationStopped) {
        onClose()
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
                appendLine("OpenAI-compatible: /v1/models, /v1/chat/completions, /v1/responses,")
                appendLine("  /v1/embeddings, /v1/images/generations (no Realtime).")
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
                    val job =
                        launch {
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

        route("/v1") {
            get("/models") {
                call.respond(openAi.listModels())
            }
            get("/models/{id}") {
                val id =
                    call.parameters["id"]
                        ?: return@get call.respond(
                            HttpStatusCode.BadRequest,
                            OpenAiErrorResponse(OpenAiErrorBody("Missing model id")),
                        )
                val model = openAi.getModel(id)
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
            post("/chat/completions") {
                try {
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
                } catch (e: OpenAiCompatException) {
                    call.respond(HttpStatusCode.fromValue(e.status), OpenAiErrorResponse(e.body))
                } catch (e: Exception) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        OpenAiErrorResponse(OpenAiErrorBody(e.message ?: "chat.completions failed")),
                    )
                }
            }
            post("/responses") {
                try {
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
                } catch (e: OpenAiCompatException) {
                    call.respond(HttpStatusCode.fromValue(e.status), OpenAiErrorResponse(e.body))
                } catch (e: Exception) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        OpenAiErrorResponse(OpenAiErrorBody(e.message ?: "responses failed")),
                    )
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
            post("/embeddings") {
                try {
                    val request = call.receive<OpenAiEmbeddingsRequest>()
                    call.respond(openAi.embeddings(request))
                } catch (e: OpenAiCompatException) {
                    call.respond(HttpStatusCode.fromValue(e.status), OpenAiErrorResponse(e.body))
                } catch (e: Exception) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        OpenAiErrorResponse(OpenAiErrorBody(e.message ?: "embeddings failed")),
                    )
                }
            }
            post("/images/generations") {
                try {
                    val request = call.receive<OpenAiImagesRequest>()
                    call.respond(openAi.images(request))
                } catch (e: OpenAiCompatException) {
                    call.respond(HttpStatusCode.fromValue(e.status), OpenAiErrorResponse(e.body))
                } catch (e: Exception) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        OpenAiErrorResponse(OpenAiErrorBody(e.message ?: "images.generations failed")),
                    )
                }
            }
        }
    }
}

/** Test helper: echo-only runtime without Metal load. */
internal fun echoRuntime(meter: Meter = Meter.None): KInferRuntime =
    KInferRuntime.start(
        config = KInferConfig(backend = PreferredBackend.Echo),
        meter = meter,
        startMetalAsync = false,
    )

/** Test helper: wrap a preloaded Metal service. */
internal fun metalRuntime(
    triton: TritonMetalService,
    meter: Meter = Meter.None,
): KInferRuntime =
    KInferRuntime.start(
        config =
            KInferConfig(
                backend = PreferredBackend.Auto,
                modelName = triton.modelName,
                modelRepositoryPath = triton.repositoryPath,
            ),
        meter = meter,
        initialTritonMetal = triton,
        startMetalAsync = false,
    )
