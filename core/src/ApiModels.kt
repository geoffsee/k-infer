package org.gsio.kkt

import kotlinx.serialization.Serializable

@Serializable
data class ChatRequest(
    val sessionId: String,
    val message: String,
    val parameters: ChatParameters? = null,
)

@Serializable
data class ChatParameters(
    val maxTokens: Int? = null,
    val temperature: Double? = null,
    val systemPrompt: String? = null,
    val enableThinking: Boolean = true,
) {
    fun validationError(): String? =
        when {
            maxTokens != null && maxTokens <= 0 -> "Max output tokens must be positive."
            temperature != null && temperature !in 0.0..2.0 -> "Temperature must be between 0 and 2."
            else -> null
        }
}

@Serializable
data class ChatResponse(
    val reply: String,
    val metrics: GenerationMetrics? = null,
    val mode: String? = null,
)

@Serializable
data class GenerationMetrics(
    val promptTokens: Int? = null,
    val generatedTokens: Int? = null,
    val ttftMs: Double? = null,
    val totalMs: Double? = null,
    val outputTokensPerSec: Double? = null,
    val inputTokensPerSec: Double? = null,
    val jniRoundTripMs: Double? = null,
    val rawJson: String? = null,
)

@Serializable
data class StreamEvent(
    val type: String,
    val text: String? = null,
    val metrics: GenerationMetrics? = null,
    val message: String? = null,
    val hint: String? = null,
    val mode: String? = null,
    val modelName: String? = null,
)

@Serializable
data class ModelLoadStage(
    val id: String,
    val label: String,
    /** pending | active | done | failed | skipped */
    val state: String = "pending",
    val durationMs: Long? = null,
)

@Serializable
data class ModelLoadProgress(
    /** idle | loading | ready | failed | skipped | cancelled */
    val state: String = "idle",
    /** resolve | jni | options | server | model_ready | warmup | done */
    val stage: String? = null,
    val message: String? = null,
    /** Approximate 0–100 progress for UI bars. */
    val percent: Int? = null,
    val modelName: String? = null,
    val error: String? = null,
    val totalBytes: Long? = null,
    val bytesLoaded: Long? = null,
    val etaMs: Long? = null,
    val stages: List<ModelLoadStage> = emptyList(),
    val lastLoadMs: Long? = null,
) {
    fun isTerminal(): Boolean = state in TERMINAL_STATES

    companion object {
        val TERMINAL_STATES = setOf("ready", "failed", "skipped", "cancelled", "idle")
    }
}

@Serializable
data class ServerHealthResponse(
    val mode: String,
    val tritonApiVersion: String? = null,
    val serverReady: Boolean = true,
    val modelName: String? = null,
    val modelReady: Boolean? = null,
    val availableModels: List<String> = emptyList(),
    val selectedModel: String? = null,
    val selectedModelVersion: String? = null,
    val modelRepositoryPath: String? = null,
    val preferredBackend: String = "auto",
    val hasOpenAiKey: Boolean = false,
    val hasGroqKey: Boolean = false,
    val lastMetrics: GenerationMetrics? = null,
    val setupHints: List<String> = emptyList(),
    val modelLoad: ModelLoadProgress? = null,
    val lastModelLoadMs: Long? = null,
    val supportsChatParameters: Boolean = false,
)

@Serializable
data class RuntimeSettingsRequest(
    val openAiApiKey: String? = null,
    val groqApiKey: String? = null,
    val preferredBackend: String? = null,
    val modelName: String? = null,
    val modelVersion: String? = null,
    val modelRepositoryPath: String? = null,
    val clearOpenAiKey: Boolean = false,
    val clearGroqKey: Boolean = false,
)

@Serializable
data class RuntimeSettingsResponse(
    val mode: String,
    val preferredBackend: String,
    val selectedModel: String?,
    val modelVersion: String? = null,
    val modelRepositoryPath: String?,
    val availableModels: List<String>,
    val hasOpenAiKey: Boolean,
    val hasGroqKey: Boolean,
    val message: String? = null,
)

@Serializable
data class SessionClearResponse(
    val cleared: Boolean,
    val sessionId: String,
)

@Serializable
data class StopResponse(
    val stopped: Boolean,
    val sessionId: String,
)

@Serializable
data class CancelLoadResponse(
    val cancelled: Boolean,
    val modelLoad: ModelLoadProgress,
)
