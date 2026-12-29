package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import org.gsio.kkt.OpenAiErrorBody

/** Media inference port; the default adapter keeps inference in-process through Triton. */
interface OpenAiMediaBackend {
    val modelName: String

    suspend fun embed(texts: List<String>): List<FloatArray>

    suspend fun embed(
        texts: List<String>,
        inferModelName: String,
    ): List<FloatArray> {
        require(inferModelName == modelName) { "Model `$inferModelName` is not available in this media backend" }
        return embed(texts)
    }

    /** Scores each formatted rerank prompt, returning one probability per prompt in input order. */
    suspend fun score(
        prompts: List<String>,
        inferModelName: String,
    ): List<Float> = error("Model `$inferModelName` does not provide rerank scoring in this media backend")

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

internal class LocalMediaBackend(
    private val chat: ChatService,
) : OpenAiMediaBackend {
    override val modelName: String get() = chat.metalOrNull()?.primaryModelRef ?: chat.resolveChatModel(null)

    override suspend fun embed(texts: List<String>): List<FloatArray> = embed(texts, modelName)

    override suspend fun embed(
        texts: List<String>,
        inferModelName: String,
    ): List<FloatArray> =
        chat.withLocalModel(inferModelName) { selected ->
            selected.service.embedWithMetrics(texts, selected.model, selected.lease).embeddings
        }

    override suspend fun score(
        prompts: List<String>,
        inferModelName: String,
    ): List<Float> =
        chat.withLocalModel(inferModelName) { selected ->
            selected.service.scoreWithMetrics(prompts, selected.model, selected.lease).scores
        }

    override suspend fun generateImage(request: OpenAiImageGeneration): ByteArray =
        chat.withLocalModel(request.inferModelName) { selected ->
            selected.service.generateImageWithMetrics(request, selected.model, selected.lease).pngBytes
        }
}

internal fun ChatService.resolveMediaModel(
    requested: String?,
    capability: String,
    backend: OpenAiMediaBackend,
): String =
    requested?.trim()?.takeIf { it.isNotEmpty() }
        ?: listModelCapabilities().firstOrNull { it.second == capability }?.first
        ?: backend.modelName

// Native failures, including linkage errors, retain the existing 501 wire response.
@Suppress("TooGenericExceptionCaught")
internal suspend fun <T> inferMedia(
    operation: String,
    model: String,
    code: String,
    hint: String,
    infer: suspend () -> T,
): T =
    try {
        infer()
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (failure: Throwable) {
        throw OpenAiCompatException(
            status = 501,
            body =
                OpenAiErrorBody(
                    message = "$operation failed on `$model`: ${failure.message}. $hint",
                    type = "not_implemented_error",
                    code = code,
                ),
            cause = failure,
        )
    }
