package org.gsio.kkt.runtime

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.engine.cio.CIO
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.header
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.http.ContentType
import io.ktor.http.contentType
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

class CloudLlmClient(
    private val http: HttpClient =
        HttpClient(CIO) {
            install(ContentNegotiation) {
                json(Json { ignoreUnknownKeys = true })
            }
        },
) : AutoCloseable {
    // Keep the public call shape used by existing runtime and external clients.
    @Suppress("LongParameterList")
    suspend fun complete(
        baseUrl: String,
        apiKey: String,
        model: String,
        systemPrompt: String,
        history: List<Pair<String, String>>,
        userMessage: String,
        temperature: Double = 0.2,
        maxTokens: Int? = null,
    ): String =
        withContext(Dispatchers.IO) {
            val messages =
                buildList {
                    add(ChatMsg(role = "system", content = systemPrompt))
                    history.forEach { (role, text) -> add(ChatMsg(role = role, content = text)) }
                    add(ChatMsg(role = "user", content = userMessage))
                }
            val response =
                http
                    .post("$baseUrl/chat/completions") {
                        header("Authorization", "Bearer $apiKey")
                        contentType(ContentType.Application.Json)
                        setBody(
                            ChatCompletionRequest(
                                model = model,
                                messages = messages,
                                temperature = temperature,
                                maxTokens = maxTokens,
                                stream = false,
                            ),
                        )
                    }.body<ChatCompletionResponse>()
            response.choices
                .firstOrNull()
                ?.message
                ?.content
                ?.trim()
                .orEmpty()
                .ifBlank { error("Cloud provider returned an empty reply") }
        }

    fun streamTokens(
        text: String,
        chunkSize: Int = 12,
    ): Flow<String> =
        flow {
            if (text.isEmpty()) return@flow
            var i = 0
            while (i < text.length) {
                val end = minOf(i + chunkSize, text.length)
                emit(text.substring(i, end))
                i = end
            }
        }.flowOn(Dispatchers.Default)

    override fun close() {
        http.close()
    }

    @Serializable
    private data class ChatCompletionRequest(
        val model: String,
        val messages: List<ChatMsg>,
        val temperature: Double = 0.2,
        @SerialName("max_tokens") val maxTokens: Int? = null,
        val stream: Boolean = false,
    )

    @Serializable
    private data class ChatMsg(
        val role: String,
        val content: String,
    )

    @Serializable
    private data class ChatCompletionResponse(
        val choices: List<Choice> = emptyList(),
    )

    @Serializable
    private data class Choice(
        val message: ChoiceMessage? = null,
    )

    @Serializable
    private data class ChoiceMessage(
        val content: String? = null,
        @SerialName("role") val role: String? = null,
    )
}
