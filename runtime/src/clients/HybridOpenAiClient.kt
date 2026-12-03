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
        val maxTokens = request.maxTokens ?: request.maxCompletionTokens ?: 96
        val temperature = (request.temperature ?: 0.2).toFloat()
        val result = chat.generateFromMessages(messages, maxTokens, temperature)
        val promptTokens =
            result.metrics?.promptTokens
                ?: estimateTokens(messages.joinToString(" ") { it.second })
        val completionTokens =
            result.metrics?.generatedTokens
                ?: estimateTokens(result.reply)
        return OpenAiChatCompletionResponse(
            id = "chatcmpl-${UUID.randomUUID().toString().take(12)}",
            created = System.currentTimeMillis() / 1000,
            model = model,
            choices =
                listOf(
                    OpenAiChatChoice(
                        message = OpenAiChatMessage(role = "assistant", content = result.reply),
                        finishReason = "stop",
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
