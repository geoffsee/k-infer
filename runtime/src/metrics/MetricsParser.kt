package org.gsio.kkt.runtime

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.GenerationMetrics

object MetricsParser {
    private val json = Json { ignoreUnknownKeys = true }

    fun fromMetalJson(
        raw: String?,
        jniRoundTripMs: Double?,
    ): GenerationMetrics {
        if (raw.isNullOrBlank()) {
            return GenerationMetrics(jniRoundTripMs = jniRoundTripMs, rawJson = raw)
        }
        return try {
            val root = json.parseToJsonElement(raw).jsonObject
            // Backends nest generation counters under "inference" beside "load"/"scheduler".
            val obj = root["inference"]?.jsonObject ?: root
            GenerationMetrics(
                promptTokens = obj["prompt_tokens"]?.jsonPrimitive?.intOrNull,
                generatedTokens = obj["generated_tokens"]?.jsonPrimitive?.intOrNull,
                ttftMs = obj["ttft_ms"]?.jsonPrimitive?.doubleOrNull,
                totalMs = obj["total_ms"]?.jsonPrimitive?.doubleOrNull,
                outputTokensPerSec = obj["output_tokens_per_sec"]?.jsonPrimitive?.doubleOrNull,
                inputTokensPerSec = obj["input_tokens_per_sec"]?.jsonPrimitive?.doubleOrNull,
                jniRoundTripMs = jniRoundTripMs,
                rawJson = raw,
            )
        } catch (_: Exception) {
            GenerationMetrics(jniRoundTripMs = jniRoundTripMs, rawJson = raw)
        }
    }

    internal fun libLlamaOutputBudget(metrics: GenerationMetrics?): Int? {
        val raw = metrics?.rawJson
        val promptTokens = metrics?.promptTokens
        if (raw == null || promptTokens == null) return null
        return try {
            val root = json.parseToJsonElement(raw) as? JsonObject
            val scheduler = root?.get("scheduler") as? JsonObject
            val reserved = (scheduler?.get("reserved_tokens") as? JsonPrimitive)?.intOrNull
            // libllama reserves exactly the tokenized prompt plus this request's output budget.
            reserved?.takeIf { promptTokens in 0 until it }?.minus(promptTokens)
        } catch (_: IllegalArgumentException) {
            null
        }
    }
}
