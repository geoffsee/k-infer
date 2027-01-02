package org.gsio.kkt

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.HttpTimeoutConfig
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.plugins.timeout
import io.ktor.client.request.delete
import io.ktor.client.request.get
import io.ktor.client.request.post
import io.ktor.client.request.prepareGet
import io.ktor.client.request.preparePost
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsChannel
import io.ktor.http.ContentType
import io.ktor.http.contentType
import io.ktor.http.isSuccess
import io.ktor.serialization.kotlinx.json.json
import io.ktor.utils.io.readLine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.json.Json

// Thin facade over the server's routes: one function per endpoint keeps the
// call sites readable, so splitting the class would only add indirection.
@Suppress("TooManyFunctions")
class ChatClient(
    baseUrl: String = "http://localhost:8080",
    private val http: HttpClient =
        HttpClient {
            install(HttpTimeout)
            install(ContentNegotiation) {
                json(
                    Json {
                        ignoreUnknownKeys = true
                        encodeDefaults = true
                    },
                )
            }
        },
) {
    var baseUrl: String = baseUrl
        private set

    private val json =
        Json {
            ignoreUnknownKeys = true
            encodeDefaults = true
        }

    fun updateBaseUrl(url: String) {
        baseUrl = url.trim().trimEnd('/')
    }

    suspend fun health(url: String = baseUrl): ServerHealthResponse = http.get("$url/health").body()

    suspend fun models(): OpenAiModelList = http.get("$baseUrl/v1/models").body()

    suspend fun applySettings(request: RuntimeSettingsRequest): RuntimeSettingsResponse =
        http
            .post("$baseUrl/settings") {
                contentType(ContentType.Application.Json)
                setBody(request)
            }.body()

    suspend fun clearSession(sessionId: String): SessionClearResponse = http.delete("$baseUrl/sessions/$sessionId").body()

    suspend fun stop(sessionId: String) {
        http.post("$baseUrl/sessions/$sessionId/stop")
    }

    suspend fun cancelModelLoad(): CancelLoadResponse = http.post("$baseUrl/model/load/cancel").body()

    // Stream errors include network and JSON decoding failures; expose both as UI events.
    @Suppress("TooGenericExceptionCaught")
    fun modelLoadStream(): Flow<ModelLoadProgress> =
        flow {
            try {
                http.prepareGet("$baseUrl/model/load/stream").execute { response ->
                    val channel = response.bodyAsChannel()
                    while (!channel.isClosedForRead) {
                        val line = channel.readLine() ?: break
                        if (line.isNotBlank()) emit(json.decodeFromString(ModelLoadProgress.serializer(), line))
                    }
                }
            } catch (error: Exception) {
                val (messageText, _) = ConnectionHints.forThrowable(error, baseUrl)
                emit(
                    ModelLoadProgress(
                        state = "failed",
                        message = messageText,
                        error = "Could not stream model-load progress.",
                    ),
                )
            }
        }

    suspend fun send(
        sessionId: String,
        message: String,
        parameters: ChatParameters? = null,
    ): ChatResponse {
        val response =
            http.post("$baseUrl/chat") {
                contentType(ContentType.Application.Json)
                setBody(ChatRequest(sessionId, message, parameters))
            }
        return response.body()
    }

    // Keep the stream error contract for transport and deserialization failures.
    @Suppress("TooGenericExceptionCaught")
    fun stream(
        sessionId: String,
        message: String,
        parameters: ChatParameters? = null,
    ): Flow<StreamEvent> {
        val url = baseUrl
        return flow {
            try {
                http
                    .preparePost("$url/chat/stream") {
                        contentType(ContentType.Application.Json)
                        setBody(ChatRequest(sessionId, message, parameters))
                    }.execute { response ->
                        val channel = response.bodyAsChannel()
                        while (!channel.isClosedForRead) {
                            val line = channel.readLine() ?: break
                            if (line.isNotBlank()) emit(json.decodeFromString(StreamEvent.serializer(), line))
                        }
                    }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                val (messageText, hint) = ConnectionHints.forThrowable(error, url)
                emit(StreamEvent(type = "error", message = messageText, hint = hint))
            }
        }
    }

    @Suppress("TooGenericExceptionCaught")
    internal fun complete(request: OpenAiChatCompletionRequest): Flow<StreamEvent> {
        val url = baseUrl
        return flow {
            val result =
                try {
                    val response =
                        http.post("$url/v1/chat/completions") {
                            // The server sends no headers until generation finishes.
                            timeout { requestTimeoutMillis = HttpTimeoutConfig.INFINITE_TIMEOUT_MS }
                            contentType(ContentType.Application.Json)
                            setBody(request)
                        }
                    if (!response.status.isSuccess()) error(response.body<OpenAiErrorResponse>().error.message)
                    response.body<OpenAiChatCompletionResponse>()
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (error: Exception) {
                    val (message, hint) = ConnectionHints.forThrowable(error, url)
                    emit(StreamEvent("error", message = message, hint = hint))
                    return@flow
                }
            emit(StreamEvent("status", modelName = result.model))
            emit(
                StreamEvent(
                    "token",
                    text =
                        result.choices
                            .firstOrNull()
                            ?.message
                            ?.content
                            .orEmpty(),
                ),
            )
            emit(StreamEvent("done"))
        }
    }
}
