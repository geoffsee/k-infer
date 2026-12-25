package org.gsio.kkt

object ConnectionHints {
    fun forThrowable(
        error: Throwable,
        baseUrl: String = "http://localhost:8080",
    ): Pair<String, String> {
        val raw = error.message.orEmpty()
        val lowered = raw.lowercase()
        // The server's own output follows and may mention models, timeouts or connections.
        return if ("server process exited" in lowered) {
            raw to "Fix the cause shown above, then retry."
        } else {
            classify(error, raw, lowered, baseUrl)
        }
    }

    private fun classify(
        error: Throwable,
        raw: String,
        lowered: String,
        baseUrl: String,
    ): Pair<String, String> =
        when {
            "connection refused" in lowered || "failed to connect" in lowered || "connect" in lowered -> {
                "Couldn't reach the chat server at $baseUrl" to
                    "Start it with `./kotlin run -m server`, or run the desktop app (it boots the server for you)."
            }

            "timed out" in lowered || "timeout" in lowered -> {
                "The chat server timed out" to
                    "Metal model load can take a minute on first run. Check `/health` or server logs, then retry."
            }

            "404" in lowered -> {
                "Chat endpoint not found" to
                    "You're likely talking to a different process on port 8080. Stop it and start k-infer's server."
            }

            "model" in lowered && ("missing" in lowered || "not found" in lowered) -> {
                "Local model weights look missing" to
                    "Set TRITON_MODEL_REPOSITORY to a Triton model repo (dirs with config.pbtxt)."
            }

            "metal" in lowered || "triton" in lowered -> {
                "Local Metal / Triton backend failed" to
                    "Check model-load progress and /health for the native bundle failure. " +
                    "Use a compatible distribution or explicit TRITON_RUNTIME_DIR."
            }

            else -> {
                "Couldn't complete the chat request: ${raw.ifBlank { error::class.simpleName ?: "unknown error" }}" to
                    "Check that the server is healthy at $baseUrl/health."
            }
        }

    fun setupHints(
        hasMetalBackend: Boolean,
        hasModelWeights: Boolean,
        hasOpenAi: Boolean,
        hasGroq: Boolean,
        isAppleSilicon: Boolean,
    ): List<String> =
        buildList {
            when {
                hasMetalBackend && hasModelWeights -> {
                    add("Local Triton Metal is available — replies stay on-device.")
                }

                !isAppleSilicon -> {
                    add("Local Metal inference needs Apple Silicon. Use OpenAI/Groq keys or echo mode on this machine.")
                }

                !hasMetalBackend -> {
                    add("Compatible native bundle/GPU unavailable. Check model-load progress; cloud keys or echo mode still work.")
                }

                !hasModelWeights -> {
                    add("No local Triton models configured. Set TRITON_MODEL_REPOSITORY / model name in Settings.")
                }
            }
            val hasLocalInference = hasMetalBackend && hasModelWeights
            if (!hasOpenAi && !hasGroq && !hasLocalInference) {
                add("No OPENAI_API_KEY / GROQ_API_KEY set — server will echo until you add one in Settings or .env.secrets.")
            }
        }
}
