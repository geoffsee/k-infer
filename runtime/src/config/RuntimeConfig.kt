package org.gsio.kkt.runtime

import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.RuntimeSettingsRequest
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicReference

enum class PreferredBackend {
    Auto,
    TritonMetal,
    OpenAI,
    Groq,
    Echo,
    Gateway,
    ;

    companion object {
        fun parse(raw: String?): PreferredBackend =
            when (raw?.trim()?.lowercase()) {
                null, "", "auto" -> Auto
                "triton-metal", "metal", "local" -> TritonMetal
                "openai" -> OpenAI
                "groq" -> Groq
                "echo" -> Echo
                "gateway" -> Gateway
                else -> Auto
            }
    }

    fun wireName(): String =
        when (this) {
            Auto -> "auto"
            TritonMetal -> "triton-metal"
            OpenAI -> "openai"
            Groq -> "groq"
            Echo -> "echo"
            Gateway -> "gateway"
        }
}

// Keep the existing named/positional constructor API, including model version and immutable store.
class RuntimeConfig
    @Suppress("LongParameterList")
    constructor(
        initialOpenAiKey: String? = System.getenv("OPENAI_API_KEY"),
        initialGroqKey: String? = System.getenv("GROQ_API_KEY"),
        initialBackend: PreferredBackend = PreferredBackend.parse(System.getenv("K_INFER_BACKEND")),
        initialModelName: String = System.getenv("TRITON_MODEL_NAME").orEmpty(),
        initialModelRepositoryPath: String? = System.getenv("TRITON_MODEL_REPOSITORY"),
        initialModelVersion: String? = System.getenv("TRITON_MODEL_VERSION"),
        /** Immutable model-store configuration; remote provisioning reads it but /settings cannot replace it. */
        val modelStore: ModelStoreConfig? = null,
        /** Immutable like [modelStore], so /settings can select the gateway but never read or redirect it. */
        val gateway: GatewayConfig? = null,
    ) {
        private val state =
            AtomicReference(
                State(
                    openAiApiKey = initialOpenAiKey?.takeIf { it.isNotBlank() },
                    groqApiKey = initialGroqKey?.takeIf { it.isNotBlank() },
                    preferredBackend = initialBackend,
                    modelName = initialModelName,
                    modelRepositoryPath = initialModelRepositoryPath?.takeIf { it.isNotBlank() },
                    modelVersion = initialModelVersion?.takeIf { it.isNotBlank() },
                ),
            )

        @Volatile
        var lastMetrics: GenerationMetrics? = null

        data class State(
            val openAiApiKey: String?,
            val groqApiKey: String?,
            val preferredBackend: PreferredBackend,
            val modelName: String,
            val modelRepositoryPath: String?,
            val modelVersion: String? = null,
        )

        fun snapshot(): State = state.get()

        fun modelRoot(): Path {
            val configured = snapshot().modelRepositoryPath?.takeIf { it.isNotBlank() }
            return Path.of(configured ?: "models").toAbsolutePath().normalize()
        }

        fun apply(request: RuntimeSettingsRequest): State {
            state.updateAndGet { current ->
                current.copy(
                    openAiApiKey =
                        when {
                            request.clearOpenAiKey -> null
                            !request.openAiApiKey.isNullOrBlank() -> request.openAiApiKey!!.trim()
                            else -> current.openAiApiKey
                        },
                    groqApiKey =
                        when {
                            request.clearGroqKey -> null
                            !request.groqApiKey.isNullOrBlank() -> request.groqApiKey!!.trim()
                            else -> current.groqApiKey
                        },
                    preferredBackend =
                        request.preferredBackend?.let(PreferredBackend::parse)
                            ?: current.preferredBackend,
                    modelName = request.modelName?.takeIf { it.isNotBlank() } ?: current.modelName,
                    modelRepositoryPath =
                        request.modelRepositoryPath?.trim()?.takeIf { it.isNotEmpty() }
                            ?: current.modelRepositoryPath,
                    modelVersion =
                        (
                            request.modelVersion
                                ?: current.modelVersion.takeIf {
                                    request.modelName.isNullOrBlank() || request.modelName == current.modelName
                                }
                        )?.trim()?.takeIf { it.isNotEmpty() },
                )
            }
            return snapshot()
        }

        fun availableModels(modelRoot: Path = modelRoot()): List<String> {
            if (!Files.isDirectory(modelRoot)) return emptyList()
            return Files.list(modelRoot).use { stream ->
                stream
                    .filter { Files.isDirectory(it) && Files.isRegularFile(it.resolve("config.pbtxt")) }
                    .map { it.fileName.toString() }
                    .sorted()
                    .toList()
            }
        }

        /** Infer OpenAI capability from `parameters { key: "task" … }` in config.pbtxt. */
        fun modelCapability(
            modelName: String,
            modelRoot: Path = modelRoot(),
        ): String {
            val configPath = modelRoot.resolve(modelName).resolve("config.pbtxt")
            if (!Files.isRegularFile(configPath)) return "chat"
            return try {
                val text = Files.readString(configPath)
                val taskMatch =
                    Regex(
                        """parameters\s*\{[^}]*key:\s*"task"[^}]*string_value:\s*"([^"]+)"""",
                        RegexOption.DOT_MATCHES_ALL,
                    ).find(text)
                        ?: Regex(
                            """key:\s*"task"\s*value:\s*\{\s*string_value:\s*"([^"]+)"""",
                        ).find(text)
                when (taskMatch?.groupValues?.getOrNull(1)?.lowercase()) {
                    "embed", "embedding", "embeddings" -> "embed"
                    "image", "images", "diffusion" -> "image"
                    else -> "chat"
                }
            } catch (_: Exception) {
                "chat"
            }
        }

        fun hasModelWeights(
            modelName: String = snapshot().modelName,
            modelRoot: Path = modelRoot(),
        ): Boolean {
            val versionDir = modelRoot.resolve(modelName).resolve("1")
            if (!Files.isDirectory(versionDir)) return false
            return Files.isRegularFile(versionDir.resolve("model.gguf")) ||
                (
                    Files.isRegularFile(versionDir.resolve("tokenizer.json")) &&
                        Files.list(versionDir).use { stream ->
                            stream.anyMatch { Files.isRegularFile(it) && it.fileName.toString().endsWith(".safetensors") }
                        }
                )
        }

        fun hasMetalBackend(): Boolean {
            val remoteOnly =
                setOf(PreferredBackend.Echo, PreferredBackend.OpenAI, PreferredBackend.Groq, PreferredBackend.Gateway)
            if (snapshot().preferredBackend in remoteOnly) return false
            return runCatching { NativeProvisioner.shared() }.isSuccess
        }

        fun isAppleSilicon(): Boolean {
            val os = System.getProperty("os.name").orEmpty().lowercase()
            val arch = System.getProperty("os.arch").orEmpty().lowercase()
            return os.contains("mac") && (arch.contains("aarch64") || arch.contains("arm"))
        }
    }
