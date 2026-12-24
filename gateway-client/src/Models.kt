package org.gsio.kkt.gateway

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class ModelObject(
    val id: String,
    val `object`: String = "model",
    val created: Long = 0,
    @SerialName("owned_by") val ownedBy: String = "",
    val status: String? = null,
    val kind: String? = null,
)

@Serializable
data class ModelsResponse(
    val data: List<ModelObject> = emptyList(),
)

private val ROUTE_ALIAS_RE =
    Regex("^(text|embedding|image|speech)-(extra-small|small|medium|large|extra-large)$")

/** Gateway aliases resolve on the server. Do not POST /v1/models/load for these ids. */
fun isRouteAlias(modelId: String): Boolean = ROUTE_ALIAS_RE.matches(modelId.trim())

@Serializable
data class ChatCompletionRequest(
    val model: String,
    val messages: List<OpenAiMessage>,
    val stream: Boolean = true,
    val temperature: Double? = null,
    @SerialName("max_tokens") val maxTokens: Int? = null,
)

@Serializable
data class OpenAiMessage(
    val role: String,
    val content: String,
)

@Serializable
data class ChatCompletionChunk(
    val choices: List<ChatChoice> = emptyList(),
    val error: OpenAiErrorBody? = null,
)

@Serializable
data class ChatCompletionResponse(
    val choices: List<ChatCompletionChoice> = emptyList(),
    val error: OpenAiErrorBody? = null,
)

@Serializable
data class ChatCompletionChoice(
    val message: ChatDelta? = null,
    @SerialName("finish_reason") val finishReason: String? = null,
)

@Serializable
data class OpenAiErrorBody(
    val message: String? = null,
    val type: String? = null,
    val code: String? = null,
)

@Serializable
data class ChatChoice(
    val delta: ChatDelta? = null,
    @SerialName("finish_reason") val finishReason: String? = null,
)

@Serializable
data class ChatDelta(
    val role: String? = null,
    val content: String? = null,
)
