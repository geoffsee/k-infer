package org.gsio.kkt

/**
 * Older local servers only accept generation options on the stateless completions route.
 * Once used, stay on that route until New chat so resetting options never loses a turn.
 */
internal class ChatHistory {
    private var server: String? = null
    private var turns = emptyList<OpenAiChatMessage>()
    private var usingCompletions = false

    fun reset() {
        turns = emptyList()
        usingCompletions = false
        server = null
    }

    fun record(
        user: String,
        answer: String,
    ) {
        turns = (turns + OpenAiChatMessage("user", user) + OpenAiChatMessage("assistant", answer)).takeLast(HISTORY_LIMIT)
    }

    fun completion(
        url: String,
        health: ServerHealthResponse?,
        parameters: ChatParameters?,
        text: String,
    ): OpenAiChatCompletionRequest? {
        if (url != server) {
            reset()
            server = url
        }
        if (parameters != null && health?.supportsChatParameters != true && health?.mode?.startsWith("triton") == true) {
            usingCompletions = true
        }
        if (!usingCompletions) return null
        return OpenAiChatCompletionRequest(
            messages =
                buildList {
                    parameters?.systemPrompt?.let { add(OpenAiChatMessage("system", it)) }
                    addAll(turns)
                    add(OpenAiChatMessage("user", text))
                },
            maxTokens = parameters?.maxTokens ?: 96,
            temperature = parameters?.temperature ?: 0.0,
            chatTemplateKwargs = OpenAiChatTemplateOptions(parameters?.enableThinking ?: true),
        )
    }

    private companion object {
        const val HISTORY_LIMIT = 12
    }
}
