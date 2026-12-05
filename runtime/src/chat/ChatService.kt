package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.last
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ConnectionHints
import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.RuntimeSettingsResponse
import org.gsio.kkt.ServerHealthResponse
import org.gsio.kkt.StreamEvent
import org.slf4j.LoggerFactory

/**
 * Process-scoped chat facade. Session memory, generation, and asynchronous model loading
 * have separate owners so health and load progress remain usable during native calls.
 */
class ChatService private constructor(
    val config: RuntimeConfig,
    private val cloud: CloudLlmClient,
    private val components: ChatComponents,
) : AutoCloseable,
    ChatSessions by components.sessions,
    LocalModelLifecycle by components.loader {
    constructor(
        config: RuntimeConfig = RuntimeConfig(),
        initialTritonMetal: TritonMetalService? = null,
        cloud: CloudLlmClient = CloudLlmClient(),
        meter: Meter = Meter.None,
        startMetalAsync: Boolean = initialTritonMetal == null,
    ) : this(config, cloud, ChatComponents(config, initialTritonMetal, cloud, meter, startMetalAsync))

    private val loader = components.loader

    fun backendMode(): String {
        val snap = config.snapshot()
        return ChatBackend.resolve(snap, metalOrNull() != null).label(snap.modelName)
    }

    fun health(): ServerHealthResponse {
        val snap = config.snapshot()
        val metal = loader.tritonMetal.get()
        val status = metal?.status()
        val load = loader.modelLoadProgress()
        val remote = loader.loadedRemote.get()
        val available =
            (
                config.availableModels() +
                    loader.provisioner.cache
                        .list()
                        .map { it.ref }
            ).distinct()
        return ServerHealthResponse(
            mode = backendMode(),
            tritonApiVersion = status?.apiVersion,
            serverReady = status?.serverReady ?: true,
            modelName = status?.modelName ?: snap.modelName.takeIf { metal != null || load.state == "loading" },
            modelReady = status?.modelReady ?: (load.state == "ready" && metal != null),
            availableModels = available,
            selectedModel = snap.modelName.takeIf { it.isNotBlank() } ?: metal?.modelName,
            selectedModelVersion = snap.modelVersion ?: remote?.version,
            modelRepositoryPath = config.modelRoot().toString(),
            preferredBackend = snap.preferredBackend.wireName(),
            hasOpenAiKey = !snap.openAiApiKey.isNullOrBlank(),
            hasGroqKey = !snap.groqApiKey.isNullOrBlank(),
            lastMetrics = config.lastMetrics,
            setupHints =
                ConnectionHints.setupHints(
                    hasMetalBackend = config.hasMetalBackend(),
                    hasModelWeights = config.hasModelWeights(snap.modelName),
                    hasOpenAi = !snap.openAiApiKey.isNullOrBlank(),
                    hasGroq = !snap.groqApiKey.isNullOrBlank(),
                    isAppleSilicon = config.isAppleSilicon(),
                ),
            modelLoad = load,
            lastModelLoadMs = loader.lastModelLoadMs.get() ?: load.lastLoadMs,
        )
    }

    fun applySettings(request: RuntimeSettingsRequest): RuntimeSettingsResponse {
        val previous = config.snapshot()
        val snap = config.apply(request)
        val pathChanged = snap.modelRepositoryPath != previous.modelRepositoryPath
        val modelChanged = snap.modelName != previous.modelName
        val versionChanged = snap.modelVersion != previous.modelVersion
        val backendChanged = snap.preferredBackend != previous.preferredBackend
        var message: String? = null
        if (listOf(pathChanged, modelChanged, versionChanged, backendChanged).any { it }) {
            message =
                loader.requestMetalLoad(
                    modelName = snap.modelName.takeIf { it.isNotBlank() },
                    modelRepositoryPath = snap.modelRepositoryPath,
                    reason = "settings",
                )
        }
        return RuntimeSettingsResponse(
            mode = backendMode(),
            preferredBackend = snap.preferredBackend.wireName(),
            selectedModel = snap.modelName.takeIf { it.isNotBlank() },
            modelVersion = snap.modelVersion,
            modelRepositoryPath = config.modelRoot().toString(),
            availableModels =
                (
                    config.availableModels() +
                        loader.provisioner.cache
                            .list()
                            .map { it.ref }
                ).distinct(),
            hasOpenAiKey = !snap.openAiApiKey.isNullOrBlank(),
            hasGroqKey = !snap.groqApiKey.isNullOrBlank(),
            message = message,
        )
    }

    suspend fun reply(
        sessionId: String,
        message: String,
    ): ChatResponse {
        var text = ""
        var metrics: GenerationMetrics? = null
        var mode = backendMode()
        streamReply(sessionId, message).collect { event ->
            when (event.type) {
                "token" -> text += event.text.orEmpty()
                "metrics" -> metrics = event.metrics
                "status" -> mode = event.mode ?: mode
                "error" -> error(event.message ?: "Chat failed")
            }
        }
        return ChatResponse(reply = text, metrics = metrics, mode = mode)
    }

    private val selectionMutex = Mutex()

    /** Stateless OpenAI-style generation, without session memory. */
    suspend fun generateFromMessages(
        messages: List<Pair<String, String>>,
        maxTokens: Int = 96,
        temperature: Float = 0.2f,
        model: String? = null,
    ): ChatResponse {
        val localStore = config.modelStore != null && wantsMetal(config.snapshot())
        if (!localStore || model.isNullOrBlank() || model == "echo") {
            return components.generation.generateFromMessages(messages, maxTokens, temperature)
        }
        return selectionMutex.withLock {
            val generation = awaitLocalModel(model, loader)
            components.generation.generateFromMessages(messages, maxTokens, temperature).also {
                check(loader.loadGeneration.get() == generation) { "Model selection changed during generation" }
            }
        }
    }

    fun streamReply(
        sessionId: String,
        message: String,
    ): Flow<StreamEvent> = components.generation.streamReply(sessionId, message)

    fun metalOrNull(): TritonMetalService? = loader.tritonMetal.get()

    fun listModelCapabilities(): List<Pair<String, String>> {
        val local = config.availableModels().map { it to config.modelCapability(it) }
        val remote =
            loader.provisioner.cache.list().map { entry ->
                entry.ref to
                    config.modelCapability(entry.manifest.modelId, entry.repository)
            }
        return local + remote
    }

    // Credential resolution, transport, and S3 service failures all leave local discovery usable.
    @Suppress("TooGenericExceptionCaught")
    suspend fun listStoredModels(): List<StoredModel> {
        val store = loader.provisioner.store ?: return emptyList()
        return try {
            S3ModelArtifactStore(store).use { it.listModels() }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            LoggerFactory
                .getLogger(ChatService::class.java)
                .warn("Remote model listing failed ({}). Returning locally available models.", error.javaClass.simpleName)
            emptyList()
        }
    }

    override fun close() {
        loader.invalidate()
        components.sessions.close()
        loader.close()
        cloud.close()
    }
}

private suspend fun ChatService.awaitLocalModel(
    model: String,
    loader: MetalModelLoader,
): Int {
    val (name, version) = splitModelRef(model)
    requireSafeModelSegment("id", name)
    version?.let { requireSafeModelSegment("version", it) }
    val previous = config.snapshot()
    if (previous.modelName != name || previous.modelVersion != version) {
        applySettings(RuntimeSettingsRequest(modelName = name, modelVersion = version.orEmpty()))
    } else if (metalOrNull() == null && loader.modelLoadProgress().state != "loading") {
        loader.requestMetalLoad(name, previous.modelRepositoryPath, "request")
    }
    val generation = loader.loadGeneration.get()
    val load = loader.streamModelLoad().last()
    check(
        load.state == "ready" && metalOrNull()?.modelName == name &&
            (version == null || loader.loadedRemote.get()?.version == version),
    ) {
        load.error ?: "Could not load `$model`: ${load.message}"
    }
    return generation
}

private class ChatComponents(
    config: RuntimeConfig,
    initialTritonMetal: TritonMetalService?,
    cloud: CloudLlmClient,
    meter: Meter,
    startMetalAsync: Boolean,
) {
    val sessions = ChatSessionState()
    val loader = MetalModelLoader(config, initialTritonMetal)
    val generation = ChatGeneration(config, loader, cloud, meter, sessions)

    init {
        if (startMetalAsync) {
            loader.requestMetalLoad(
                modelName = config.snapshot().modelName.takeIf { it.isNotBlank() },
                modelRepositoryPath = config.snapshot().modelRepositoryPath,
                reason = "startup",
            )
        }
    }
}
