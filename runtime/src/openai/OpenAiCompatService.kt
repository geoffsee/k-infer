package org.gsio.kkt.runtime

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.OpenAiChatChunkChoice
import org.gsio.kkt.OpenAiChatCompletionChunk
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse
import org.gsio.kkt.OpenAiChatDelta
import org.gsio.kkt.OpenAiEmbeddingData
import org.gsio.kkt.OpenAiEmbeddingsRequest
import org.gsio.kkt.OpenAiEmbeddingsResponse
import org.gsio.kkt.OpenAiErrorBody
import org.gsio.kkt.OpenAiImageData
import org.gsio.kkt.OpenAiImagesRequest
import org.gsio.kkt.OpenAiImagesResponse
import org.gsio.kkt.OpenAiModel
import org.gsio.kkt.OpenAiModelList
import org.gsio.kkt.OpenAiResponseContentPart
import org.gsio.kkt.OpenAiResponseObject
import org.gsio.kkt.OpenAiResponseOutputItem
import org.gsio.kkt.OpenAiResponseUsage
import org.gsio.kkt.OpenAiResponsesRequest
import org.gsio.kkt.OpenAiUsage
import java.util.Base64
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap

/** OpenAI-compatible /v1 API surface backed by [ChatService] / [OpenAiClient]. */
class OpenAiCompatService(
    private val chat: ChatService,
    private val client: OpenAiClient = HybridOpenAiClient(chat),
) {
    private val responses = ConcurrentHashMap<String, OpenAiResponseObject>()
    private val json = Json { ignoreUnknownKeys = true }

    fun listModels(): OpenAiModelList {
        val now = System.currentTimeMillis() / 1000
        val discovered =
            chat.listModelCapabilities().map { (id, capability) ->
                OpenAiModel(id = id, created = now, capability = capability)
            }
        val extras =
            buildList {
                if (discovered.none { it.capability == "chat" }) {
                    add(OpenAiModel(id = "echo", created = now, capability = "chat"))
                }
            }
        return OpenAiModelList(data = discovered + extras)
    }

    fun getModel(id: String): OpenAiModel? = listModels().data.firstOrNull { it.id == id }

    suspend fun chatCompletion(request: OpenAiChatCompletionRequest): OpenAiChatCompletionResponse {
        val resolved = request.copy(model = resolveChatModel(request.model))
        return client.complete(resolved)
    }

    fun streamChatCompletion(request: OpenAiChatCompletionRequest): Flow<String> =
        flow {
            val model = resolveChatModel(request.model)
            val messages =
                request.messages.mapNotNull { msg ->
                    val content = msg.content?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    msg.role to content
                }
            require(messages.any { it.first == "user" }) { "messages must include a user turn" }
            val maxTokens = request.maxTokens ?: request.maxCompletionTokens ?: 96
            val temperature = (request.temperature ?: 0.2).toFloat()
            val id = "chatcmpl-${UUID.randomUUID().toString().take(12)}"
            val created = System.currentTimeMillis() / 1000

            emit(
                encodeChunk(
                    OpenAiChatCompletionChunk(
                        id = id,
                        created = created,
                        model = model,
                        choices =
                            listOf(
                                OpenAiChatChunkChoice(delta = OpenAiChatDelta(role = "assistant")),
                            ),
                    ),
                ),
            )

            val result = chat.generateFromMessages(messages, maxTokens, temperature)
            for (piece in chunkText(result.reply)) {
                emit(
                    encodeChunk(
                        OpenAiChatCompletionChunk(
                            id = id,
                            created = created,
                            model = model,
                            choices =
                                listOf(
                                    OpenAiChatChunkChoice(delta = OpenAiChatDelta(content = piece)),
                                ),
                        ),
                    ),
                )
            }
            emit(
                encodeChunk(
                    OpenAiChatCompletionChunk(
                        id = id,
                        created = created,
                        model = model,
                        choices =
                            listOf(
                                OpenAiChatChunkChoice(
                                    delta = OpenAiChatDelta(),
                                    finishReason = "stop",
                                ),
                            ),
                    ),
                ),
            )
            emit("[DONE]")
        }

    suspend fun createResponse(request: OpenAiResponsesRequest): OpenAiResponseObject {
        val model = resolveChatModel(request.model)
        val messages = mutableListOf<Pair<String, String>>()
        request.instructions?.takeIf { it.isNotBlank() }?.let { messages += "system" to it }
        request.previousResponseId?.let { prevId ->
            val prev =
                responses[prevId]
                    ?: error("previous_response_id `$prevId` not found")
            messages += "assistant" to prev.outputText()
        }
        messages += parseResponsesInput(request.input)
        require(messages.any { it.first == "user" }) { "input must include user text" }

        val maxTokens = request.maxOutputTokens ?: 96
        val temperature = (request.temperature ?: 0.2).toFloat()
        val result = chat.generateFromMessages(messages, maxTokens, temperature)
        val id = "resp_${UUID.randomUUID().toString().replace("-", "").take(24)}"
        val created = System.currentTimeMillis() / 1000
        val promptTokens = result.metrics?.promptTokens ?: estimateTokens(messages.joinToString(" ") { it.second })
        val completionTokens = result.metrics?.generatedTokens ?: estimateTokens(result.reply)
        val obj =
            OpenAiResponseObject(
                id = id,
                created_at = created,
                model = model,
                status = "completed",
                output =
                    listOf(
                        OpenAiResponseOutputItem(
                            id = "msg_${UUID.randomUUID().toString().take(12)}",
                            content = listOf(OpenAiResponseContentPart(text = result.reply)),
                        ),
                    ),
                usage =
                    OpenAiResponseUsage(
                        inputTokens = promptTokens,
                        outputTokens = completionTokens,
                        totalTokens = promptTokens + completionTokens,
                    ),
                previousResponseId = request.previousResponseId,
            )
        responses[id] = obj
        return obj
    }

    fun streamResponse(request: OpenAiResponsesRequest): Flow<String> =
        flow {
            val completed = createResponse(request)
            val inProgress = completed.copy(status = "in_progress", output = emptyList())
            emit(sse("response.created", json.encodeToString(OpenAiResponseObject.serializer(), inProgress)))
            val text = completed.outputText()
            for (piece in chunkText(text)) {
                val deltaJson =
                    buildString {
                        append("""{"type":"response.output_text.delta","delta":""")
                        append(json.encodeToString(JsonPrimitive.serializer(), JsonPrimitive(piece)))
                        append('}')
                    }
                emit(sse("response.output_text.delta", deltaJson))
            }
            emit(sse("response.completed", json.encodeToString(OpenAiResponseObject.serializer(), completed)))
        }

    private fun sse(
        event: String,
        data: String,
    ): String = "event: $event\ndata: $data\n\n"

    fun getResponse(id: String): OpenAiResponseObject? = responses[id]

    suspend fun embeddings(request: OpenAiEmbeddingsRequest): OpenAiEmbeddingsResponse {
        val model = resolveEmbedModel(request.model)
        val texts = parseEmbeddingInput(request.input)
        require(texts.isNotEmpty()) { "input must not be empty" }
        val metal =
            chat.metalOrNull()
                ?: throw OpenAiCompatException(
                    status = 501,
                    body =
                        OpenAiErrorBody(
                            message =
                                "No local Metal model loaded for embeddings. " +
                                    "Load a Triton Metal model (chat checkpoint with EMBEDDING output, or task=embed).",
                            type = "not_implemented_error",
                            code = "embeddings_unavailable",
                        ),
                )
        val vectors =
            try {
                metal.embed(texts)
            } catch (t: Throwable) {
                throw OpenAiCompatException(
                    status = 501,
                    body =
                        OpenAiErrorBody(
                            message =
                                "Embeddings failed on `${metal.modelName}`: ${t.message}. " +
                                    "Ensure config.pbtxt declares output EMBEDDING (FP32) or parameters.task=embed.",
                            type = "not_implemented_error",
                            code = "embeddings_unavailable",
                        ),
                )
            }
        val promptTokens = texts.sumOf { estimateTokens(it) }
        return OpenAiEmbeddingsResponse(
            data =
                vectors.mapIndexed { index, vec ->
                    OpenAiEmbeddingData(embedding = vec.toList(), index = index)
                },
            model = model,
            usage =
                OpenAiUsage(
                    promptTokens = promptTokens,
                    completionTokens = 0,
                    totalTokens = promptTokens,
                ),
        )
    }

    suspend fun images(request: OpenAiImagesRequest): OpenAiImagesResponse {
        val prompt = request.prompt.trim()
        require(prompt.isNotEmpty()) { "prompt must not be blank" }
        val metal =
            chat.metalOrNull()
                ?: throw OpenAiCompatException(
                    status = 501,
                    body =
                        OpenAiErrorBody(
                            message =
                                "No local Metal image model loaded. " +
                                    "Add a Triton model with parameters.task=image (FLUX.2-klein path).",
                            type = "not_implemented_error",
                            code = "images_unavailable",
                        ),
                )
        val imageModel =
            request.model?.takeIf { it.isNotBlank() }
                ?: chat.listModelCapabilities().firstOrNull { it.second == "image" }?.first
                ?: metal.modelName
        val (width, height) = parseSize(request.size)
        val png =
            try {
                metal.generateImage(
                    prompt = prompt,
                    width = width,
                    height = height,
                    steps = 4,
                    seed = prompt.hashCode().toLong(),
                    inferModelName = imageModel,
                )
            } catch (t: Throwable) {
                throw OpenAiCompatException(
                    status = 501,
                    body =
                        OpenAiErrorBody(
                            message =
                                "Image generation failed on `$imageModel`: ${t.message}. " +
                                    "Load a model with parameters.task=image.",
                            type = "not_implemented_error",
                            code = "images_unavailable",
                        ),
                )
            }
        val b64 = Base64.getEncoder().encodeToString(png)
        return OpenAiImagesResponse(
            created = System.currentTimeMillis() / 1000,
            data = listOf(OpenAiImageData(b64_json = b64)),
        )
    }

    private fun resolveChatModel(requested: String?): String {
        val snap = chat.config.snapshot()
        val metal = chat.metalOrNull()?.modelName
        return requested?.takeIf { it.isNotBlank() }
            ?: snap.modelName.takeIf { it.isNotBlank() }
            ?: metal
            ?: "echo"
    }

    private fun resolveEmbedModel(requested: String?): String {
        val embedNamed = chat.listModelCapabilities().firstOrNull { it.second == "embed" }?.first
        return requested?.takeIf { it.isNotBlank() }
            ?: embedNamed
            ?: resolveChatModel(null)
    }

    private fun parseResponsesInput(input: JsonElement?): List<Pair<String, String>> {
        if (input == null) return emptyList()
        return when (input) {
            is JsonPrimitive -> {
                listOf("user" to (input.contentOrNull ?: input.toString()))
            }

            is JsonArray -> {
                input.mapNotNull { el ->
                    val obj = el.jsonObject
                    val role = obj["role"]?.jsonPrimitive?.contentOrNull ?: "user"
                    val contentEl = obj["content"]
                    val content =
                        when (contentEl) {
                            null -> {
                                return@mapNotNull null
                            }

                            is JsonPrimitive -> {
                                contentEl.contentOrNull
                            }

                            is JsonArray -> {
                                contentEl
                                    .mapNotNull { part ->
                                        part.jsonObject["text"]?.jsonPrimitive?.contentOrNull
                                            ?: part.jsonPrimitive.contentOrNull
                                    }.joinToString("")
                            }

                            else -> {
                                contentEl.toString()
                            }
                        } ?: return@mapNotNull null
                    role to content
                }
            }

            else -> {
                val text =
                    input.jsonObject["text"]?.jsonPrimitive?.contentOrNull
                        ?: input.toString()
                listOf("user" to text)
            }
        }
    }

    private fun parseEmbeddingInput(input: JsonElement): List<String> =
        when (input) {
            is JsonPrimitive -> {
                listOf(input.contentOrNull ?: input.toString())
            }

            is JsonArray -> {
                input.map { el ->
                    when (el) {
                        is JsonPrimitive -> el.contentOrNull ?: el.toString()
                        else -> el.toString()
                    }
                }
            }

            else -> {
                listOf(input.toString())
            }
        }

    private fun parseSize(size: String?): Pair<Int, Int> {
        val raw = size?.lowercase()?.trim().orEmpty()
        val match = Regex("""(\d+)\s*[x×]\s*(\d+)""").find(raw)
        if (match != null) {
            val w = match.groupValues[1].toInt().coerceIn(64, 1024)
            val h = match.groupValues[2].toInt().coerceIn(64, 1024)
            return w to h
        }
        return 512 to 512
    }

    private fun encodeChunk(chunk: OpenAiChatCompletionChunk): String = json.encodeToString(OpenAiChatCompletionChunk.serializer(), chunk)

    private fun chunkText(
        text: String,
        size: Int = 16,
    ): List<String> {
        if (text.isEmpty()) return listOf("")
        val out = mutableListOf<String>()
        var i = 0
        while (i < text.length) {
            val end = minOf(i + size, text.length)
            out += text.substring(i, end)
            i = end
        }
        return out
    }

    private fun estimateTokens(text: String): Int = maxOf(1, (text.length + 3) / 4)

    private fun OpenAiResponseObject.outputText(): String = output.flatMap { it.content }.joinToString("") { it.text }
}

class OpenAiCompatException(
    val status: Int,
    val body: OpenAiErrorBody,
) : Exception(body.message)
