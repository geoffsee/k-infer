package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.last
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.gsio.kkt.ChatParameters
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ConnectionHints
import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.RuntimeSettingsResponse
import org.gsio.kkt.ServerHealthResponse
import org.gsio.kkt.StreamEvent
import org.slf4j.LoggerFactory
import java.nio.file.Files
import java.nio.file.Path

/**
 * Process-scoped chat facade. Session memory, generation, and asynchronous model loading
 * have separate owners so health and load progress remain usable during native calls.
 */
@Suppress("TooManyFunctions") // The public facade and its internal model-naming variant share one lease path.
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
        return ChatBackend
            .resolve(snap, metalOrNull() != null, gatewayAvailable = config.gateway != null)
            .label(snap.modelName)
    }

    fun health(): ServerHealthResponse {
        val snap = config.snapshot()
        val metal = loader.tritonMetal.get()
        val status = metal?.status()
        val load = loader.modelLoadProgress()
        val remote = loader.loadedRemote.get()?.takeIf { snap.modelName.isBlank() || it.modelName == snap.modelName }
        val available =
            (
                config.availableModels() +
                    loader.provisioner.cache
                        .list()
                        .map { it.ref }
            ).distinct()
        return ServerHealthResponse(
            supportsChatParameters = true,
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
                    hasGateway = config.gateway != null && snap.preferredBackend == PreferredBackend.Gateway,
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
        parameters: ChatParameters? = null,
    ): ChatResponse {
        var text = ""
        var metrics: GenerationMetrics? = null
        var mode = backendMode()
        streamReply(sessionId, message, parameters).collect { event ->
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
    ): ChatResponse = generateWithModel(messages, maxTokens, temperature, model).response

    /** Like [generateFromMessages], also naming the local model that generated the reply. */
    internal suspend fun generateWithModel(
        messages: List<Pair<String, String>>,
        maxTokens: Int?,
        temperature: Float,
        model: String?,
        enableThinking: Boolean = true,
    ): GeneratedReply {
        val input = ChatInput.fromMessages(messages, maxTokens, temperature)
        val requested = model?.trim()?.takeIf { it.isNotEmpty() }
        val local = if (requested == null) defaultLocalChatModel() else requested.takeIf(::canRouteLocalChat)
        if (local == null) {
            return components.generation.generateFromMessages(
                messages,
                input,
                requestedModel = model,
                enableThinking = enableThinking,
            )
        }
        return withLocalChat(local) { selected ->
            components.generation.generateFromMessages(messages, input, selected, enableThinking = enableThinking)
        }
    }

    private suspend fun <T> withLocalChat(
        ref: String,
        infer: suspend (LeasedModel) -> T,
    ): T =
        withLocalModel(ref) { selected ->
            if (selected.model.concurrentGeneration) {
                infer(selected)
            } else {
                selected.model.generationMutex.withLock { infer(selected) }
            }
        }

    private fun defaultLocalChatModel(): String? = resolveChatModel(null).takeIf(::canRouteLocalChat)

    private fun canRouteLocalChat(ref: String): Boolean {
        val snap = config.snapshot()
        if (ref == ECHO_MODEL_ID || !wantsMetal(snap)) return false
        return metalOrNull() != null || config.modelStore != null ||
            snap.preferredBackend == PreferredBackend.TritonMetal ||
            loader.modelLoadProgress().state == "loading" || splitModelRef(ref).first in config.availableModels()
    }

    internal suspend fun <T> withLocalModel(
        ref: String,
        infer: suspend (LeasedModel) -> T,
    ): T {
        val (name, version) = requireModelRef(ref)
        require(name != ECHO_MODEL_ID) { "The echo model does not provide Triton inference" }
        val (service, lease, repository) =
            selectionMutex.withLock {
                check(wantsMetal(config.snapshot())) { "The selected backend does not provide local Triton inference" }
                val active = metalOrNull() ?: startLocalModel(name, version, loader)
                val repository = config.modelRoot().takeIf(Files::isDirectory) ?: Path.of(active.repositoryPath)
                val lease = active.tryGenerationLease() ?: error("The local Triton service is being replaced")
                Triple(active, lease, repository)
            }
        return lease.use {
            val request = currentCoroutineContext()
            service.withModel(
                ref,
                repository,
                lease,
                provision = { id, revision ->
                    loader.provisioner.provision(repository, id, revision, allowDownload = true, cancelled = { !request.isActive })
                },
            ) { target ->
                val resolvedRef = if (target.nativeName == service.modelName) service.primaryModelRef else target.ref
                infer(LeasedModel(service, lease, target, resolvedRef))
            }
        }
    }

    fun streamReply(
        sessionId: String,
        message: String,
        parameters: ChatParameters? = null,
    ): Flow<StreamEvent> =
        components.generation.streamReply(sessionId, message, ::defaultLocalChatModel, parameters) { ref, input ->
            withLocalChat(ref) { selected -> components.generation.metalReply(input, selected, parameters?.enableThinking ?: true) }
        }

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
        components.generation.close()
    }
}

/** Validate the requested version against the exact service that will be leased. */
internal fun matchesGenerationModel(
    name: String,
    version: String?,
    requested: String,
): Boolean {
    val (requestedName, requestedVersion) = splitModelRef(requested)
    return name == requestedName && (requestedVersion == null || version == requestedVersion)
}

/** Bootstrap the shared server without changing the configured default model. */
private suspend fun ChatService.startLocalModel(
    name: String,
    version: String?,
    loader: MetalModelLoader,
): TritonMetalService {
    if (loader.modelLoadProgress().state == "loading") {
        loader.streamModelLoad().last()
        metalOrNull()?.let { return it }
    }
    check(wantsMetal(config.snapshot())) { "The selected backend does not provide local Triton inference" }
    loader.requestMetalLoad(name, config.snapshot().modelRepositoryPath, "request", version)
    val load = loader.streamModelLoad().last()
    return checkNotNull(metalOrNull()?.takeIf { load.state == "ready" }) {
        load.error ?: "Could not load `$name`: ${load.message}"
    }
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
