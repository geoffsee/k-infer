package org.gsio.kkt.runtime

import org.gsio.kkt.OpenAiChatChoice
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse
import org.gsio.kkt.OpenAiChatMessage
import org.gsio.kkt.OpenAiUsage
import java.util.UUID

/**
 * OpenAI-wire client over [ChatService]'s sealed backend fallback.
 * Metering happens once inside [ChatService.generateFromMessages].
 */
internal class HybridOpenAiClient(
    private val chat: ChatService,
) : OpenAiClient {
    override suspend fun complete(request: OpenAiChatCompletionRequest): OpenAiChatCompletionResponse {
        val model =
            request.model?.takeIf { it.isNotBlank() }
                ?: chat.config
                    .snapshot()
                    .modelName
                    .takeIf { it.isNotBlank() }
                ?: chat.backendMode()
        val messages =
            request.messages.mapNotNull { msg ->
                val content = msg.content?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                msg.role to content
            }
        require(messages.any { it.first == "user" }) { "messages must include a user turn" }
        val requestedLimit = request.maxTokens ?: request.maxCompletionTokens
        val temperature = (request.temperature ?: DEFAULT_TEMPERATURE).toFloat()
        val generated =
            chat.generateWithModel(messages, requestedLimit, temperature, model, request.chatTemplateKwargs?.enableThinking ?: true)
        val result = generated.response
        val maxTokens = completionLimitFor(requestedLimit, result.metrics)
        val promptTokens =
            result.metrics?.promptTokens
                ?: estimateTokens(messages.joinToString(" ") { it.second })
        val completionTokens = completionTokensFor(result.metrics?.generatedTokens, result.reply, maxTokens)
        return OpenAiChatCompletionResponse(
            id = "chatcmpl-${UUID.randomUUID().toString().take(COMPLETION_ID_LENGTH)}",
            created = System.currentTimeMillis() / MILLIS_PER_SECOND,
            model = generated.localModel ?: model,
            choices =
                listOf(
                    OpenAiChatChoice(
                        message = OpenAiChatMessage(role = "assistant", content = result.reply),
                        finishReason = finishReasonFor(result.metrics?.generatedTokens, maxTokens),
                    ),
                ),
            usage =
                OpenAiUsage(
                    promptTokens = promptTokens,
                    completionTokens = completionTokens,
                    totalTokens = promptTokens + completionTokens,
                ),
        )
    }
}
