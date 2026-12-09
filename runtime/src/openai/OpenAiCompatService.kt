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
    private val mediaBackend: (() -> OpenAiMediaBackend?) = { chat.metalOrNull()?.let(::MetalMediaBackend) },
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
            val maxTokens = request.maxTokens ?: request.maxCompletionTokens ?: DEFAULT_MAX_TOKENS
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

            val result = chat.generateFromMessages(messages, maxTokens, temperature, model)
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
                                    finishReason = finishReasonFor(result.metrics?.generatedTokens, maxTokens),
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
        val model = chat.resolveEmbedModel(request.model)
        val texts = parseEmbeddingInput(request.input)
        require(texts.isNotEmpty()) { "input must not be empty" }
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

        // Native failures, including linkage errors, retain the existing 501 wire response.
        @Suppress("TooGenericExceptionCaught")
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
                    cause = t,
                )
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

    suspend fun images(request: OpenAiImagesRequest): OpenAiImagesResponse {
        val prompt = request.prompt.trim()
        require(prompt.isNotEmpty()) { "prompt must not be blank" }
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
        val imageModel =
            request.model?.takeIf { it.isNotBlank() }
                ?: chat.listModelCapabilities().firstOrNull { it.second == "image" }?.first
                ?: metal.modelName
        val (width, height) = parseSize(request.size)
        // Native failures, including linkage errors, retain the existing 501 wire response.
        @Suppress("TooGenericExceptionCaught")
        val png =
            try {
                metal.generateImage(
                    OpenAiImageGeneration(
                        prompt = prompt,
                        width = width,
                        height = height,
                        steps = IMAGE_STEPS,
                        seed = prompt.hashCode().toLong(),
                        inferModelName = imageModel,
                    ),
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
                    cause = t,
                )
            }
        val b64 = Base64.getEncoder().encodeToString(png)
        return OpenAiImagesResponse(
            created = System.currentTimeMillis() / MILLIS_PER_SECOND,
            data = listOf(OpenAiImageData(b64Json = b64)),
        )
    }

    private fun resolveChatModel(requested: String?): String = chat.resolveChatModel(requested)
}

private fun ChatService.resolveChatModel(requested: String?): String {
    val snap = config.snapshot()
    val metal = metalOrNull()?.modelName
    return requested?.takeIf { it.isNotBlank() }
        ?: snap.modelName.takeIf { it.isNotBlank() }?.let { name -> snap.modelVersion?.let { "$name@$it" } ?: name }
        ?: metal
        ?: "echo"
}

private fun ChatService.resolveEmbedModel(requested: String?): String {
    val embedNamed = listModelCapabilities().firstOrNull { it.second == "embed" }?.first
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

/** Media inference port; the default adapter keeps inference in-process through Triton. */
interface OpenAiMediaBackend {
    val modelName: String

    suspend fun embed(texts: List<String>): List<FloatArray>

    suspend fun generateImage(request: OpenAiImageGeneration): ByteArray
}

data class OpenAiImageGeneration(
    val prompt: String,
    val width: Int,
    val height: Int,
    val steps: Int,
    val seed: Long,
    val inferModelName: String,
)

private class MetalMediaBackend(
    private val metal: TritonMetalService,
) : OpenAiMediaBackend {
    override val modelName: String get() = metal.modelName

    override suspend fun embed(texts: List<String>): List<FloatArray> = metal.embed(texts)

    override suspend fun generateImage(request: OpenAiImageGeneration): ByteArray =
        metal.generateImage(
            prompt = request.prompt,
            width = request.width,
            height = request.height,
            steps = request.steps,
            seed = request.seed,
            inferModelName = request.inferModelName,
        )
}
