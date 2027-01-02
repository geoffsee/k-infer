package org.gsio.kkt

/** Draft values for the request-parameter panel, each kept as text until validated. */
internal data class ParameterFields(
    val tokens: String = "",
    val temperature: String = "",
    val prompt: String = "",
    val thinking: Boolean = true,
) {
    private val options =
        ChatParameters(
            maxTokens = tokens.trim().toIntOrNull(),
            temperature = temperature.trim().toDoubleOrNull(),
            systemPrompt = prompt.trim().ifEmpty { null },
            enableThinking = thinking,
        )
    val invalidLimit = tokens.isNotBlank() && (options.maxTokens ?: 0) < 1
    val invalidTemp = temperature.isNotBlank() && (options.temperature ?: Double.NaN) !in 0.0..2.0
    val valid = !invalidLimit && !invalidTemp
    val parameters = options.takeUnless { it == ChatParameters() }
}
