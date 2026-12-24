package org.gsio.kkt.runtime

/** Reserved model id that always answers with the built-in echo backend. */
internal const val ECHO_MODEL_ID = "echo"

internal enum class ChatBackend {
    Metal,
    OpenAI,
    Groq,
    Echo,
    Gateway,
    ;

    fun label(modelName: String): String =
        when (this) {
            Metal -> "triton-metal ($modelName)"
            OpenAI -> "openai"
            Groq -> "groq"
            Echo -> "echo"
            Gateway -> "gateway"
        }

    fun modelId(localModel: String): String =
        when (this) {
            Metal -> localModel
            OpenAI -> "gpt-4o-mini"
            Groq -> "llama-3.1-8b-instant"
            Echo -> "echo"
            Gateway -> "gateway"
        }

    companion object {
        fun resolve(
            snap: RuntimeConfig.State,
            metalAvailable: Boolean,
            gatewayAvailable: Boolean = false,
        ): ChatBackend {
            val available =
                buildList {
                    if (metalAvailable) add(Metal)
                    if (!snap.openAiApiKey.isNullOrBlank()) add(OpenAI)
                    if (!snap.groqApiKey.isNullOrBlank()) add(Groq)
                    add(Echo)
                    // Listed after Echo so Auto never sends prompts to the gateway.
                    if (gatewayAvailable) add(Gateway)
                }
            val preferred =
                when (snap.preferredBackend) {
                    PreferredBackend.Auto -> available.first()
                    PreferredBackend.TritonMetal -> Metal
                    PreferredBackend.OpenAI -> OpenAI
                    PreferredBackend.Groq -> Groq
                    PreferredBackend.Echo -> Echo
                    PreferredBackend.Gateway -> Gateway
                }
            return preferred.takeIf { it in available } ?: Echo
        }
    }
}
