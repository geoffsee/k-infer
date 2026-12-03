package org.gsio.kkt.runtime

import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse

/**
 * Typed inference port. Wire contracts stay open so cloud (or tests) can
 * supply custom implementations; backends inside k-infer are a sealed set.
 */
fun interface Client<Req, Res> {
    suspend fun complete(request: Req): Res
}

typealias OpenAiClient = Client<OpenAiChatCompletionRequest, OpenAiChatCompletionResponse>

/** Placeholder Anthropic wire types until a real Messages client ships. */
data class AnthropicMessagesRequest(
    val model: String,
    val messages: List<AnthropicMessage> = emptyList(),
    val maxTokens: Int = 256,
)

data class AnthropicMessage(
    val role: String,
    val content: String,
)

data class AnthropicMessagesResponse(
    val id: String,
    val model: String,
    val content: String,
)

typealias AnthropicClient = Client<AnthropicMessagesRequest, AnthropicMessagesResponse>

/** Factories for remote / custom clients (no [KInferRuntime] required). */
object Clients {
    fun openAi(
        apiKey: String,
        model: String = "gpt-4o-mini",
        baseUrl: String = "https://api.openai.com/v1",
        meter: Meter = Meter.None,
    ): OpenAiClient =
        RemoteOpenAiClient(
            baseUrl = baseUrl,
            apiKey = apiKey,
            defaultModel = model,
            backendLabel = "openai",
            meter = meter,
        )

    fun groq(
        apiKey: String,
        model: String = "llama-3.1-8b-instant",
        meter: Meter = Meter.None,
    ): OpenAiClient =
        RemoteOpenAiClient(
            baseUrl = "https://api.groq.com/openai/v1",
            apiKey = apiKey,
            defaultModel = model,
            backendLabel = "groq",
            meter = meter,
        )

    fun anthropic(
        apiKey: String,
        model: String = "claude-sonnet-4-20250514",
        meter: Meter = Meter.None,
    ): AnthropicClient =
        AnthropicClient {
            error("Anthropic client is not implemented yet (key length=${apiKey.length}, model=$model, meter=$meter)")
        }

    fun <Req, Res> custom(block: suspend (Req) -> Res): Client<Req, Res> = Client(block)
}
