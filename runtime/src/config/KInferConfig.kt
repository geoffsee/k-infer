package org.gsio.kkt.runtime

/**
 * Process-scoped runtime configuration. Backend preference is a closed set
 * owned by k-infer; wire [Client] types stay open for cloud/custom impls.
 */
data class KInferConfig(
    val backend: PreferredBackend = PreferredBackend.Auto,
    val modelName: String = "",
    val modelRepositoryPath: String? = null,
    val openAiApiKey: String? = null,
    val groqApiKey: String? = null,
    /** Null until a model store config file exists. */
    val modelStore: ModelStoreConfig? = null,
    /** Null until a gateway URL is configured. */
    val gateway: GatewayConfig? = null,
) {
    fun toRuntimeConfig(): RuntimeConfig =
        RuntimeConfig(
            initialOpenAiKey = openAiApiKey,
            initialGroqKey = groqApiKey,
            initialBackend = backend,
            initialModelName = modelName,
            initialModelRepositoryPath = modelRepositoryPath,
            modelStore = modelStore,
            gateway = gateway,
        )

    companion object {
        fun fromEnv(): KInferConfig =
            KInferConfig(
                backend = PreferredBackend.parse(System.getenv("K_INFER_BACKEND")),
                modelName = System.getenv("TRITON_MODEL_NAME").orEmpty(),
                modelRepositoryPath = System.getenv("TRITON_MODEL_REPOSITORY"),
                openAiApiKey = System.getenv("OPENAI_API_KEY"),
                groqApiKey = System.getenv("GROQ_API_KEY"),
                modelStore = ModelStoreConfig.fromEnv(),
                gateway = GatewayConfig.fromEnv(),
            )
    }
}
