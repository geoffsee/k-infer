// Kept close to the upstream client, so these structural rules are relaxed for this file.
@file:Suppress("ReturnCount", "MagicNumber", "CyclomaticComplexMethod", "LoopWithTooManyJumpStatements")

package org.gsio.kkt.gateway

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.HttpRequestBuilder
import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.client.request.post
import io.ktor.client.request.preparePost
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsChannel
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.http.isSuccess
import io.ktor.serialization.kotlinx.json.json
import io.ktor.utils.io.readLine
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * OpenAI-compatible client for a remote inference gateway.
 *
 * [baseUrl] is the gateway origin only, with no `/v1` suffix.
 * [apiKey] is sent as a bearer token.
 * Optional [instanceId] sends `X-Instance-Id`; [affinityKey] sends `X-Affinity-Key`.
 */
class GatewayClient(
    baseUrl: String,
    apiKey: String,
    instanceId: String? = null,
    affinityKey: String? = null,
    private val client: HttpClient = defaultClient(),
) {
    private var baseUrl: String = baseUrl.trimEnd('/')
    private var apiKey: String = apiKey
    private var instanceId: String? = instanceId?.takeIf { it.isNotBlank() }
    private var affinityKey: String? = affinityKey?.takeIf { it.isNotBlank() }
    private var refreshBearer: (suspend () -> String?)? = null

    private val json =
        Json {
            ignoreUnknownKeys = true
            isLenient = true
        }

    fun updateConfig(
        baseUrl: String,
        apiKey: String,
        instanceId: String? = this.instanceId,
        affinityKey: String? = this.affinityKey,
    ) {
        this.baseUrl = baseUrl.trimEnd('/')
        this.apiKey = apiKey
        this.instanceId = instanceId?.takeIf { it.isNotBlank() }
        this.affinityKey = affinityKey?.takeIf { it.isNotBlank() }
    }

    /** Called once on HTTP 401. Return a new bearer token to retry, or null to surface the 401. */
    fun setRefreshHandler(handler: (suspend () -> String?)?) {
        refreshBearer = handler
    }

    fun close() {
        client.close()
    }

    suspend fun listModels(): ModelsResponse {
        val response = authorizedGet("$baseUrl/v1/models")
        if (!response.status.isSuccess()) {
            throw GatewayException(response.status.value, response.status.description)
        }
        return response.body()
    }

    /** Host-local load. The gateway ignores this for routed aliases. */
    suspend fun loadModel(model: String) {
        val response =
            authorizedPost("$baseUrl/v1/models/load") {
                contentType(ContentType.Application.Json)
                setBody(LoadModelRequest(model))
            }
        if (!response.status.isSuccess()) {
            val detail = runCatching { response.body<String>() }.getOrElse { response.status.description }
            throw GatewayException(response.status.value, detail)
        }
    }

    fun streamChat(
        model: String,
        messages: List<OpenAiMessage>,
    ): Flow<String> =
        flow {
            var retried = false
            while (true) {
                var shouldRetry = false
                client
                    .preparePost("$baseUrl/ai/v1/chat/completions") {
                        applyAuth()
                        contentType(ContentType.Application.Json)
                        header(HttpHeaders.Accept, "text/event-stream")
                        setBody(
                            ChatCompletionRequest(
                                model = model,
                                messages = messages,
                                stream = true,
                            ),
                        )
                    }.execute { response ->
                        if (response.status == HttpStatusCode.Unauthorized && !retried) {
                            val refreshed = refreshBearer?.invoke()
                            if (refreshed != null) {
                                apiKey = refreshed
                                retried = true
                                shouldRetry = true
                                return@execute
                            }
                        }
                        if (!response.status.isSuccess()) {
                            val detail = runCatching { response.body<String>() }.getOrElse { response.status.description }
                            throw GatewayException(response.status.value, detail)
                        }
                        val channel = response.bodyAsChannel()
                        while (!channel.isClosedForRead) {
                            val line = channel.readLine() ?: break
                            val piece =
                                try {
                                    decodeStreamPiece(json, line) ?: continue
                                } catch (_: StreamDone) {
                                    break
                                }
                            if (piece.isNotEmpty()) emit(piece)
                        }
                    }
                if (!shouldRetry) break
            }
        }

    suspend fun completeChat(
        model: String,
        messages: List<OpenAiMessage>,
        temperature: Double? = null,
        maxTokens: Int? = null,
    ): String {
        val response =
            authorizedPost("$baseUrl/ai/v1/chat/completions") {
                contentType(ContentType.Application.Json)
                setBody(
                    ChatCompletionRequest(
                        model = model,
                        messages = messages,
                        stream = false,
                        temperature = temperature,
                        maxTokens = maxTokens,
                    ),
                )
            }
        if (!response.status.isSuccess()) {
            val detail = runCatching { response.body<String>() }.getOrElse { response.status.description }
            throw GatewayException(response.status.value, detail)
        }
        val body = response.body<ChatCompletionResponse>()
        body.error
            ?.message
            ?.takeIf { it.isNotBlank() }
            ?.let { throw GatewayException(200, it) }
        return body.choices
            .firstOrNull()
            ?.message
            ?.content
            .orEmpty()
    }

    private suspend fun authorizedGet(url: String): HttpResponse {
        val first = client.get(url) { applyAuth() }
        if (first.status != HttpStatusCode.Unauthorized) return first
        val refreshed = refreshBearer?.invoke() ?: return first
        apiKey = refreshed
        return client.get(url) { applyAuth() }
    }

    private suspend fun authorizedPost(
        url: String,
        block: HttpRequestBuilder.() -> Unit,
    ): HttpResponse {
        val first =
            client.post(url) {
                applyAuth()
                block()
            }
        if (first.status != HttpStatusCode.Unauthorized) return first
        val refreshed = refreshBearer?.invoke() ?: return first
        apiKey = refreshed
        return client.post(url) {
            applyAuth()
            block()
        }
    }

    private fun HttpRequestBuilder.applyAuth() {
        if (apiKey.isNotBlank()) {
            header(HttpHeaders.Authorization, "Bearer $apiKey")
        }
        instanceId?.let { header("X-Instance-Id", it) }
        affinityKey?.let { header("X-Affinity-Key", it) }
    }

    companion object {
        fun defaultClient(): HttpClient =
            HttpClient {
                install(ContentNegotiation) {
                    json(
                        Json {
                            ignoreUnknownKeys = true
                            isLenient = true
                            encodeDefaults = true
                            explicitNulls = false
                        },
                    )
                }
                install(HttpTimeout) {
                    requestTimeoutMillis = 300_000
                    connectTimeoutMillis = 30_000
                    socketTimeoutMillis = 300_000
                }
            }
    }
}

class GatewayException(
    val status: Int,
    val detail: String,
) : IllegalStateException(if (detail.isBlank()) "HTTP $status" else "HTTP $status: $detail")

@Serializable
private data class LoadModelRequest(
    val model: String,
)

/** Returns text to emit, null to skip the line, or throws [StreamDone] on `[DONE]`. */
internal fun decodeStreamPiece(
    json: Json,
    line: String,
): String? {
    if (!line.startsWith("data:")) return null
    val data = line.removePrefix("data:").trim()
    if (data.isEmpty()) return null
    if (data == "[DONE]") throw StreamDone
    val chunk =
        runCatching {
            json.decodeFromString(ChatCompletionChunk.serializer(), data)
        }.getOrNull() ?: return null
    val err = chunk.error?.message
    if (!err.isNullOrBlank()) {
        throw GatewayException(200, err)
    }
    return chunk.choices
        .firstOrNull()
        ?.delta
        ?.content
}

internal object StreamDone : RuntimeException()
