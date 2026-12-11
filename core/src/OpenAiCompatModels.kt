package org.gsio.kkt

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement

// --- Models ---

@Serializable
data class OpenAiModelList(
    val `object`: String = "list",
    val data: List<OpenAiModel> = emptyList(),
)

@Serializable
data class OpenAiModel(
    val id: String,
    val `object`: String = "model",
    val created: Long = 0L,
    @SerialName("owned_by") val ownedBy: String = "k-infer",
    /** Materialized capabilities: chat, embed, image. Bucket entries: unknown (packaged) or snapshot (raw). */
    val capability: String = "chat",
)

// --- Chat Completions ---

@Serializable
data class OpenAiChatCompletionRequest(
    val model: String? = null,
    val messages: List<OpenAiChatMessage> = emptyList(),
    val temperature: Double? = null,
    @SerialName("max_tokens") val maxTokens: Int? = null,
    @SerialName("max_completion_tokens") val maxCompletionTokens: Int? = null,
    val stream: Boolean = false,
    @SerialName("top_p") val topP: Double? = null,
    val n: Int? = null,
    val stop: JsonElement? = null,
    val user: String? = null,
    @SerialName("chat_template_kwargs") val chatTemplateKwargs: OpenAiChatTemplateOptions? = null,
)

@Serializable
data class OpenAiChatTemplateOptions(
    @SerialName("enable_thinking") val enableThinking: Boolean? = null,
)

@Serializable
data class OpenAiChatMessage(
    val role: String,
    /** Plain string content; multimodal arrays are ignored for local inference. */
    val content: String? = null,
    val name: String? = null,
)

@Serializable
data class OpenAiChatCompletionResponse(
    val id: String,
    val `object`: String = "chat.completion",
    val created: Long,
    val model: String,
    val choices: List<OpenAiChatChoice> = emptyList(),
    val usage: OpenAiUsage? = null,
)

@Serializable
data class OpenAiChatChoice(
    val index: Int = 0,
    val message: OpenAiChatMessage,
    @SerialName("finish_reason") val finishReason: String? = "stop",
)

@Serializable
data class OpenAiChatCompletionChunk(
    val id: String,
    val `object`: String = "chat.completion.chunk",
    val created: Long,
    val model: String,
    val choices: List<OpenAiChatChunkChoice> = emptyList(),
    val usage: OpenAiUsage? = null,
)

@Serializable
data class OpenAiChatChunkChoice(
    val index: Int = 0,
    val delta: OpenAiChatDelta = OpenAiChatDelta(),
    @SerialName("finish_reason") val finishReason: String? = null,
)

@Serializable
data class OpenAiChatDelta(
    val role: String? = null,
    val content: String? = null,
)

@Serializable
data class OpenAiUsage(
    @SerialName("prompt_tokens") val promptTokens: Int = 0,
    @SerialName("completion_tokens") val completionTokens: Int = 0,
    @SerialName("total_tokens") val totalTokens: Int = 0,
)

// --- Responses API ---

@Serializable
data class OpenAiResponsesRequest(
    val model: String? = null,
    /** String or structured input; we accept a JSON string or message list via JsonElement. */
    val input: JsonElement? = null,
    val instructions: String? = null,
    val temperature: Double? = null,
    @SerialName("max_output_tokens") val maxOutputTokens: Int? = null,
    val stream: Boolean = false,
    @SerialName("previous_response_id") val previousResponseId: String? = null,
)

@Serializable
data class OpenAiResponseObject(
    val id: String,
    val `object`: String = "response",
    @SerialName("created_at") val createdAt: Long,
    val model: String,
    val status: String = "completed",
    val output: List<OpenAiResponseOutputItem> = emptyList(),
    val usage: OpenAiResponseUsage? = null,
    @SerialName("previous_response_id") val previousResponseId: String? = null,
    val error: OpenAiErrorBody? = null,
)

@Serializable
data class OpenAiResponseOutputItem(
    val id: String,
    val type: String = "message",
    val role: String = "assistant",
    val status: String = "completed",
    val content: List<OpenAiResponseContentPart> = emptyList(),
)

@Serializable
data class OpenAiResponseContentPart(
    val type: String = "output_text",
    val text: String = "",
)

@Serializable
data class OpenAiResponseUsage(
    @SerialName("input_tokens") val inputTokens: Int = 0,
    @SerialName("output_tokens") val outputTokens: Int = 0,
    @SerialName("total_tokens") val totalTokens: Int = 0,
)

// --- Embeddings ---

@Serializable
data class OpenAiEmbeddingsRequest(
    val model: String? = null,
    /** String, string[], or token arrays — we coerce to text list. */
    val input: JsonElement,
    @SerialName("encoding_format") val encodingFormat: String? = "float",
    val dimensions: Int? = null,
    val user: String? = null,
)

@Serializable
data class OpenAiEmbeddingsResponse(
    val `object`: String = "list",
    val data: List<OpenAiEmbeddingData> = emptyList(),
    val model: String,
    val usage: OpenAiUsage? = null,
)

@Serializable
data class OpenAiEmbeddingData(
    val `object`: String = "embedding",
    val embedding: List<Float>,
    val index: Int,
)

// --- Images ---

@Serializable
data class OpenAiImagesRequest(
    val model: String? = null,
    val prompt: String,
    val n: Int? = 1,
    val size: String? = "512x512",
    @SerialName("response_format") val responseFormat: String? = "b64_json",
    val quality: String? = null,
    val style: String? = null,
    val user: String? = null,
)

@Serializable
data class OpenAiImagesResponse(
    val created: Long,
    val data: List<OpenAiImageData> = emptyList(),
)

@Serializable
data class OpenAiImageData(
    @SerialName("b64_json") val b64Json: String? = null,
    val url: String? = null,
    @SerialName("revised_prompt") val revisedPrompt: String? = null,
)

// --- Errors ---

@Serializable
data class OpenAiErrorResponse(
    val error: OpenAiErrorBody,
)

@Serializable
data class OpenAiErrorBody(
    val message: String,
    val type: String = "invalid_request_error",
    val param: String? = null,
    val code: String? = null,
)
