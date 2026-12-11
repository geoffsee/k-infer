package org.gsio.kkt.runtime

import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.OpenAiChatChoice
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse
import org.gsio.kkt.OpenAiChatMessage
import org.gsio.kkt.OpenAiUsage
import java.util.UUID

/** Single-backend OpenAI-wire client (OpenAI or Groq). Meters itself. */
internal class RemoteOpenAiClient(
    private val baseUrl: String,
    private val apiKey: String,
    private val defaultModel: String,
    private val backendLabel: String,
    private val meter: Meter,
    private val cloud: CloudLlmClient = CloudLlmClient(),
) : OpenAiClient,
    AutoCloseable {
    override suspend fun complete(request: OpenAiChatCompletionRequest): OpenAiChatCompletionResponse {
        val started = System.nanoTime()
        val model = request.model?.takeIf { it.isNotBlank() } ?: defaultModel
        val messages =
            request.messages.mapNotNull { msg ->
                val content = msg.content?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                msg.role to content
            }
        require(messages.any { it.first == "user" }) { "messages must include a user turn" }
        val system =
            messages.firstOrNull { it.first == "system" }?.second
                ?: "You are a helpful assistant. Answer concisely."
        val history = messages.filter { it.first == "user" || it.first == "assistant" }
        val lastUser =
            history.lastOrNull { it.first == "user" }?.second
                ?: error("At least one user message is required")
        val prior = if (history.lastOrNull()?.first == "user") history.dropLast(1) else history
        val reply =
            cloud.complete(
                baseUrl = baseUrl,
                apiKey = apiKey,
                model = model,
                systemPrompt = system,
                history = prior,
                userMessage = lastUser,
            )
        val promptTokens = estimateTokens(messages.joinToString(" ") { it.second })
        val completionTokens = estimateTokens(reply)
        meter.record(
            Usage(
                backend = backendLabel,
                model = model,
                promptTokens = promptTokens,
                completionTokens = completionTokens,
                latencyMs = (System.nanoTime() - started) / 1_000_000L,
            ),
        )
        return OpenAiChatCompletionResponse(
            id = "chatcmpl-${UUID.randomUUID().toString().take(COMPLETION_ID_LENGTH)}",
            created = System.currentTimeMillis() / MILLIS_PER_SECOND,
            model = model,
            choices =
                listOf(
                    OpenAiChatChoice(
                        message = OpenAiChatMessage(role = "assistant", content = reply),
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

    override fun close() {
        cloud.close()
    }
}

internal const val DEFAULT_MAX_TOKENS = 96
internal const val DEFAULT_TEMPERATURE = 0.2
internal const val COMPLETION_ID_LENGTH = 12
internal const val MILLIS_PER_SECOND = 1000
internal const val CHARS_PER_TOKEN = 4

internal fun estimateTokens(text: String): Int = (text.length / CHARS_PER_TOKEN).coerceAtLeast(1)

internal fun completionLimitFor(
    requestedLimit: Int?,
    metrics: GenerationMetrics?,
): Int = requestedLimit ?: MetricsParser.libLlamaOutputBudget(metrics) ?: DEFAULT_MAX_TOKENS

/**
 * Reported completion tokens. Backend counts already include any thinking section and stay
 * within the limit; the character estimate used without metrics is capped to the same limit.
 */
internal fun completionTokensFor(
    generatedTokens: Int?,
    reply: String,
    maxTokens: Int,
): Int = (generatedTokens ?: estimateTokens(reply)).coerceAtMost(maxTokens)

/** Only a backend-reported count proves the token limit stopped generation. */
internal fun finishReasonFor(
    generatedTokens: Int?,
    maxTokens: Int,
): String = if (generatedTokens != null && generatedTokens >= maxTokens) "length" else "stop"
