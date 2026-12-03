package org.gsio.kkt.runtime

import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicReference
import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.RuntimeSettingsRequest

/** In-process Triton backends, relative to a Triton backend directory: Metal on macOS, CUDA on Linux. */
internal val LOCAL_BACKEND_LIBRARIES = listOf("metal/libtriton_metal.so", "cuda/libtriton_cuda.so")

enum class PreferredBackend {
    Auto,
    TritonMetal,
    OpenAI,
    Groq,
    Echo,
    ;

    companion object {
        fun parse(raw: String?): PreferredBackend = when (raw?.trim()?.lowercase()) {
            null, "", "auto" -> Auto
            "triton-metal", "metal", "local" -> TritonMetal
            "openai" -> OpenAI
            "groq" -> Groq
            "echo" -> Echo
            else -> Auto
        }
    }

    fun wireName(): String = when (this) {
        Auto -> "auto"
        TritonMetal -> "triton-metal"
        OpenAI -> "openai"
        Groq -> "groq"
        Echo -> "echo"
    }
}

class RuntimeConfig(
    initialOpenAiKey: String? = System.getenv("OPENAI_API_KEY"),
    initialGroqKey: String? = System.getenv("GROQ_API_KEY"),
    initialBackend: PreferredBackend = PreferredBackend.parse(System.getenv("K_INFER_BACKEND")),
    initialModelName: String = System.getenv("TRITON_MODEL_NAME").orEmpty(),
    initialModelRepositoryPath: String? = System.getenv("TRITON_MODEL_REPOSITORY"),
) {
    private val state = AtomicReference(
        State(
            openAiApiKey = initialOpenAiKey?.takeIf { it.isNotBlank() },
            groqApiKey = initialGroqKey?.takeIf { it.isNotBlank() },
            preferredBackend = initialBackend,
            modelName = initialModelName,
            modelRepositoryPath = initialModelRepositoryPath?.takeIf { it.isNotBlank() },
        )
    )

    @Volatile
    var lastMetrics: GenerationMetrics? = null

    data class State(
        val openAiApiKey: String?,
        val groqApiKey: String?,
        val preferredBackend: PreferredBackend,
        val modelName: String,
        val modelRepositoryPath: String?,
    )

    fun snapshot(): State = state.get()

    fun modelRoot(): Path {
        val configured = snapshot().modelRepositoryPath?.takeIf { it.isNotBlank() }
        return Path.of(configured ?: "models").toAbsolutePath().normalize()
    }

    fun apply(request: RuntimeSettingsRequest): State {
        state.updateAndGet { current ->
            current.copy(
                openAiApiKey = when {
                    request.clearOpenAiKey -> null
                    !request.openAiApiKey.isNullOrBlank() -> request.openAiApiKey!!.trim()
                    else -> current.openAiApiKey
                },
                groqApiKey = when {
                    request.clearGroqKey -> null
                    !request.groqApiKey.isNullOrBlank() -> request.groqApiKey!!.trim()
                    else -> current.groqApiKey
                },
                preferredBackend = request.preferredBackend?.let(PreferredBackend::parse)
                    ?: current.preferredBackend,
                modelName = request.modelName?.takeIf { it.isNotBlank() } ?: current.modelName,
                modelRepositoryPath = request.modelRepositoryPath?.trim()?.takeIf { it.isNotEmpty() }
                    ?: current.modelRepositoryPath,
            )
        }
        return snapshot()
    }

    fun availableModels(modelRoot: Path = modelRoot()): List<String> {
        if (!Files.isDirectory(modelRoot)) return emptyList()
        return Files.list(modelRoot).use { stream ->
            stream.filter { Files.isDirectory(it) && Files.isRegularFile(it.resolve("config.pbtxt")) }
                .map { it.fileName.toString() }
                .sorted()
                .toList()
        }
    }

    /** Infer OpenAI capability from `parameters { key: "task" … }` in config.pbtxt. */
    fun modelCapability(modelName: String, modelRoot: Path = modelRoot()): String {
        val configPath = modelRoot.resolve(modelName).resolve("config.pbtxt")
        if (!Files.isRegularFile(configPath)) return "chat"
        return try {
            val text = Files.readString(configPath)
            val taskMatch = Regex(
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

    fun hasModelWeights(modelName: String = snapshot().modelName, modelRoot: Path = modelRoot()): Boolean {
        val versionDir = modelRoot.resolve(modelName).resolve("1")
        if (!Files.isDirectory(versionDir)) return false
        if (Files.isRegularFile(versionDir.resolve("tokenizer.json"))) {
            if (Files.isRegularFile(versionDir.resolve("model.safetensors"))) return true
            return Files.list(versionDir).use { stream ->
                stream.anyMatch { it.fileName.toString().endsWith(".safetensors") }
            }
        }
        return false
    }

    fun hasMetalBackend(): Boolean {
        val tritonHome = System.getenv("TRITON_HOME")?.takeIf { it.isNotBlank() }
            ?: "${System.getProperty("user.home")}/tritonserver"
        val backendDirs = listOf(
            Path.of(tritonHome, "backends"),
            Path.of("/opt/tritonserver/backends"),
            Path.of("vendor/javacpp-presets/tritonserver/cppbuild/macosx-arm64/backends"),
        )
        return backendDirs.any { dir -> LOCAL_BACKEND_LIBRARIES.any { Files.isRegularFile(dir.resolve(it)) } }
    }

    fun isAppleSilicon(): Boolean {
        val os = System.getProperty("os.name").orEmpty().lowercase()
        val arch = System.getProperty("os.arch").orEmpty().lowercase()
        return os.contains("mac") && (arch.contains("aarch64") || arch.contains("arm"))
    }
}
