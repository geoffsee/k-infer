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

internal class StreamingReply {
    private var assembled = ""
    private var hint: String? = null

    fun accept(
        event: StreamEvent,
        metrics: GenerationMetrics?,
    ): ChatMessage? =
        when (event.type) {
            "token" -> {
                assembled += event.text.orEmpty()
                ChatMessage(ChatRole.Assistant, assembled, streaming = true)
            }

            "metrics" -> {
                ChatMessage(ChatRole.Assistant, assembled, streaming = true, metrics = event.metrics)
            }

            "error" -> {
                assembled = event.message ?: assembled.ifBlank { "Request failed" }
                hint = event.hint
                ChatMessage(ChatRole.Assistant, assembled, errorHint = hint)
            }

            "done" -> {
                ChatMessage(
                    ChatRole.Assistant,
                    assembled.ifBlank { "(empty reply)" },
                    metrics = metrics,
                    errorHint = hint,
                )
            }

            else -> {
                null
            }
        }
}

private const val SESSION_SUFFIX_LENGTH = 8
private const val RATE_PRECISION = 10.0
