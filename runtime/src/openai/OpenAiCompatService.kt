package org.gsio.kkt.runtime

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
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
import org.gsio.kkt.OpenAiRerankRequest
import org.gsio.kkt.OpenAiRerankResponse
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
    private val mediaBackend: (() -> OpenAiMediaBackend?) = { LocalMediaBackend(chat) },
) {
    private val responses = ConcurrentHashMap<String, OpenAiResponseObject>()
    private val json = Json { ignoreUnknownKeys = true }

    fun listModels(): OpenAiModelList {
        val now = System.currentTimeMillis() / MILLIS_PER_SECOND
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
        val stored =
            runBlocking { chat.listStoredModels() }.map { model ->
                OpenAiModel(
                    id = model.ref,
                    created = now,
                    capability =
                        if (model.loadable) {
                            "chat"
                        } else if (model.snapshot) {
                            "snapshot"
                        } else {
                            "unknown"
                        },
                )
            }
        return OpenAiModelList(data = (discovered + stored + extras).distinctBy { it.id })
    }

    fun getModel(id: String): OpenAiModel? = listModels().data.firstOrNull { it.id == id }

    suspend fun chatCompletion(request: OpenAiChatCompletionRequest): OpenAiChatCompletionResponse {
        val resolved = request.copy(model = chat.resolveChatModel(request.model))
        return client.complete(resolved)
    }

    fun streamChatCompletion(request: OpenAiChatCompletionRequest): Flow<String> =
        flow {
            val model = chat.resolveChatModel(request.model)
            val messages =
                request.messages.mapNotNull { msg ->
                    val content = msg.content?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    msg.role to content
                }
            require(messages.any { it.first == "user" }) { "messages must include a user turn" }
            val requestedLimit = request.maxTokens ?: request.maxCompletionTokens
            val temperature = (request.temperature ?: DEFAULT_TEMPERATURE).toFloat()
            val id = "chatcmpl-${UUID.randomUUID().toString().take(COMPLETION_ID_LENGTH)}"
            val created = System.currentTimeMillis() / MILLIS_PER_SECOND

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

            val generated =
                chat.generateWithModel(messages, requestedLimit, temperature, model, request.chatTemplateKwargs?.enableThinking ?: true)
            for (piece in chunkText(generated.response.reply)) {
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
            val metrics = generated.response.metrics
            val finishReason = finishReasonFor(metrics?.generatedTokens, completionLimitFor(requestedLimit, metrics))
            emit(
                encodeChunk(
                    OpenAiChatCompletionChunk(
                        id = id,
                        created = created,
                        model = model,
                        choices = listOf(OpenAiChatChunkChoice(delta = OpenAiChatDelta(), finishReason = finishReason)),
                    ),
                ),
            )
            emit("[DONE]")
        }

    suspend fun createResponse(request: OpenAiResponsesRequest): OpenAiResponseObject {
        val model = chat.resolveChatModel(request.model)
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

        val maxTokens = request.maxOutputTokens ?: DEFAULT_MAX_TOKENS
        val temperature = (request.temperature ?: DEFAULT_TEMPERATURE).toFloat()
        val generated = chat.generateWithModel(messages, maxTokens, temperature, model)
        val result = generated.response
        val id = "resp_${UUID.randomUUID().toString().replace("-", "").take(RESPONSE_ID_LENGTH)}"
        val created = System.currentTimeMillis() / MILLIS_PER_SECOND
        val promptTokens = result.metrics?.promptTokens ?: estimateResponseTokens(messages.joinToString(" ") { it.second })
        val completionTokens = completionTokensFor(result.metrics?.generatedTokens, result.reply, maxTokens)
        val obj =
            OpenAiResponseObject(
                id = id,
                createdAt = created,
                model = generated.localModel ?: model,
                status = "completed",
                output =
                    listOf(
                        OpenAiResponseOutputItem(
                            id = "msg_${UUID.randomUUID().toString().take(COMPLETION_ID_LENGTH)}",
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

    fun getResponse(id: String): OpenAiResponseObject? = responses[id]

    suspend fun embeddings(request: OpenAiEmbeddingsRequest): OpenAiEmbeddingsResponse {
        val texts = parseEmbeddingInput(request.input)
        require(texts.isNotEmpty()) { "input must not be empty" }
        request.model
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?.let(::requireModelRef)
        val metal =
            mediaBackend()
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

        val model = chat.resolveMediaModel(request.model, "embed", metal)

        val vectors =
            inferMedia("Embeddings", model, "embeddings_unavailable", "Ensure the model declares an EMBEDDING (FP32) output.") {
                metal.embed(texts, model)
            }
        val promptTokens = texts.sumOf { estimateResponseTokens(it) }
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

    suspend fun rerank(request: OpenAiRerankRequest): OpenAiRerankResponse {
        validateRerankRequest(request)
        request.model
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?.let(::requireModelRef)
        val backend =
            mediaBackend()
                ?: throw OpenAiCompatException(
                    status = 501,
                    body =
                        OpenAiErrorBody(
                            message = "No local rerank model loaded. Load a Triton model with parameters.task=rerank.",
                            type = "not_implemented_error",
                            code = "rerank_unavailable",
                        ),
                )
        val model = chat.resolveMediaModel(request.model, "rerank", backend)
        val prompts = request.documents.map { Qwen3Rerank.composePrompt(request.query, it, request.instruct) }
        val results =
            inferMedia("Rerank", model, "rerank_unavailable", "Load a model with parameters.task=rerank and an FP32 SCORE output.") {
                rankRerankResults(request, backend.score(prompts, model))
            }
        val promptTokens = prompts.sumOf { estimateResponseTokens(it) }
        return OpenAiRerankResponse(
            id = "rerank-${UUID.randomUUID().toString().take(COMPLETION_ID_LENGTH)}",
            results = results,
            model = model,
            usage = OpenAiUsage(promptTokens = promptTokens, completionTokens = 0, totalTokens = promptTokens),
        )
    }

    suspend fun images(request: OpenAiImagesRequest): OpenAiImagesResponse {
        val prompt = request.prompt.trim()
        require(prompt.isNotEmpty()) { "prompt must not be blank" }
        request.model
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?.let(::requireModelRef)
        val metal =
            mediaBackend()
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
        val imageModel = chat.resolveMediaModel(request.model, "image", metal)
        val (width, height) = parseSize(request.size)
        val png =
            inferMedia("Image generation", imageModel, "images_unavailable", "Load a model with parameters.task=image.") {
                metal.generateImage(OpenAiImageGeneration(prompt, width, height, IMAGE_STEPS, prompt.hashCode().toLong(), imageModel))
            }
        val b64 = Base64.getEncoder().encodeToString(png)
        return OpenAiImagesResponse(
            created = System.currentTimeMillis() / MILLIS_PER_SECOND,
            data = listOf(OpenAiImageData(b64Json = b64)),
        )
    }
}

internal fun ChatService.resolveChatModel(requested: String?): String =
    requested?.takeIf { it.isNotBlank() } ?: config.snapshot().let { snap ->
        snap.modelName.takeIf { it.isNotBlank() }?.let { name -> snap.modelVersion?.let { "$name@$it" } ?: name }
            ?: metalOrNull()?.takeIf { it.supportsChatGeneration }?.primaryModelRef
            ?: snap.takeIf(::wantsMetal)?.let { listModelCapabilities().firstOrNull { it.second == "chat" }?.first }
            ?: "echo"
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
        val w = match.groupValues[1].toInt().coerceIn(MIN_IMAGE_SIZE, MAX_IMAGE_SIZE)
        val h = match.groupValues[2].toInt().coerceIn(MIN_IMAGE_SIZE, MAX_IMAGE_SIZE)
        return w to h
    }
    return DEFAULT_IMAGE_SIZE to DEFAULT_IMAGE_SIZE
}

private fun encodeChunk(chunk: OpenAiChatCompletionChunk): String = wireJson.encodeToString(OpenAiChatCompletionChunk.serializer(), chunk)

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

private fun estimateResponseTokens(text: String): Int = maxOf(1, (text.length + CHARS_PER_TOKEN - 1) / CHARS_PER_TOKEN)

private fun OpenAiResponseObject.outputText(): String = output.flatMap { it.content }.joinToString("") { it.text }

class OpenAiCompatException(
    val status: Int,
    val body: OpenAiErrorBody,
    cause: Throwable? = null,
) : Exception(body.message, cause)

private const val RESPONSE_ID_LENGTH = 24
private const val IMAGE_STEPS = 4
private const val MIN_IMAGE_SIZE = 64
private const val MAX_IMAGE_SIZE = 1024
private const val DEFAULT_IMAGE_SIZE = 512
private val wireJson = Json { ignoreUnknownKeys = true }

private fun sse(
    event: String,
    data: String,
): String = "event: $event\ndata: $data\n\n"
