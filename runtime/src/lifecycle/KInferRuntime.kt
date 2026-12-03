package org.gsio.kkt.runtime

/**
 * Process-scoped inference lifecycle. Call [start] once from the composition root;
 * use [client] for OpenAI-wire chat. [chat] covers sessions, health, Metal load,
 * embeddings, and images until those grow their own [Client] surfaces.
 *
 * Runtime produces the client — never construct a runtime from an existing client.
 */
class KInferRuntime private constructor(
    val chat: ChatService,
    val client: OpenAiClient,
    private val openAiCompat: OpenAiCompatService,
) : AutoCloseable {
    /** OpenAI-compatible /v1 helpers (models, chat, responses, embeddings, images). */
    fun openAiCompat(): OpenAiCompatService = openAiCompat

    override fun close() {
        chat.close()
    }

    companion object {
        fun start(
            config: KInferConfig = KInferConfig.fromEnv(),
            meter: Meter = Meter.None,
            initialTritonMetal: TritonMetalService? = null,
            startMetalAsync: Boolean = initialTritonMetal == null,
        ): KInferRuntime {
            val chat =
                ChatService(
                    config = config.toRuntimeConfig(),
                    initialTritonMetal = initialTritonMetal,
                    meter = meter,
                    startMetalAsync = startMetalAsync,
                )
            val client = HybridOpenAiClient(chat)
            return KInferRuntime(
                chat = chat,
                client = client,
                openAiCompat = OpenAiCompatService(chat, client),
            )
        }
    }
}
