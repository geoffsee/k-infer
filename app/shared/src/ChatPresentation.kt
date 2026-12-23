package org.gsio.kkt

import kotlin.math.round

internal fun healthStatus(h: ServerHealthResponse): String {
    val load = h.modelLoad
    return when (load?.state) {
        "loading" -> {
            load.message ?: "Loading model…"
        }

        "failed", "cancelled" -> {
            listOfNotNull(load.message, load.error).joinToString(" — ")
        }

        "ready" -> {
            buildString {
                append(h.setupHints.firstOrNull() ?: "Backend: ${h.mode}")
                (h.lastModelLoadMs ?: load.lastLoadMs)?.let { append(" · last load ${it}ms") }
            }
        }

        else -> {
            h.setupHints.firstOrNull() ?: "Backend: ${h.mode}"
        }
    }
}

internal fun keyStatus(health: ServerHealthResponse): String =
    buildString {
        append("keys: ")
        append(if (health.hasOpenAiKey) "openai " else "")
        append(if (health.hasGroqKey) "groq" else "")
        if (!health.hasOpenAiKey && !health.hasGroqKey) append("none")
    }.trim()

internal fun metricsStatus(metrics: GenerationMetrics): String =
    buildString {
        metrics.ttftMs?.let { append("TTFT ${it.toInt()}ms  ") }
        metrics.outputTokensPerSec?.let { append("${formatRate(it)} tok/s  ") }
        metrics.generatedTokens?.let { append("$it gen  ") }
        metrics.totalMs?.let { append("total ${it.toInt()}ms") }
    }.trim()

internal fun newSessionId(): String {
    val alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    return buildString {
        append("session-")
        repeat(SESSION_SUFFIX_LENGTH) { append(alphabet.random()) }
    }
}

internal fun formatRate(value: Double): String = (round(value * RATE_PRECISION) / RATE_PRECISION).toString()

internal class StreamingReply(
    modelName: String? = null,
) {
    var message = ChatMessage(ChatRole.Assistant, "", streaming = true, modelName = modelName?.takeIf { it.isNotBlank() })
        private set

    var assembled = ""
        private set
    private var hint: String? = null

    fun accept(
        event: StreamEvent,
        metrics: GenerationMetrics?,
    ): ChatMessage? {
        message =
            when (event.type) {
                "status" -> {
                    // Older servers embed the local model reference in the backend label.
                    val name =
                        event.modelName?.takeIf { it.isNotBlank() }
                            ?: event.mode
                                ?.takeIf { it.startsWith("triton-metal (") && it.endsWith(")") }
                                ?.removeSurrounding("triton-metal (", ")")
                                ?.takeIf { it.isNotBlank() }
                            ?: message.modelName
                    message.copy(modelName = name)
                }

                "token" -> {
                    assembled += event.text.orEmpty()
                    message.copy(text = assembled, streaming = true)
                }

                "metrics" -> {
                    message.copy(text = assembled, streaming = true, metrics = event.metrics)
                }

                "error" -> {
                    assembled = event.message ?: assembled.ifBlank { "Request failed" }
                    hint = event.hint
                    message.copy(text = assembled, streaming = false, errorHint = hint)
                }

                "done" -> {
                    message.copy(
                        text = assembled.ifBlank { "(empty reply)" },
                        streaming = false,
                        metrics = metrics,
                        errorHint = hint,
                    )
                }

                else -> {
                    return null
                }
            }
        return message
    }
}

private const val SESSION_SUFFIX_LENGTH = 8
private const val RATE_PRECISION = 10.0
