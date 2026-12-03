package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.flow.transformWhile
import kotlinx.coroutines.runBlocking
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ConnectionHints
import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.RuntimeSettingsResponse
import org.gsio.kkt.ServerHealthResponse
import org.gsio.kkt.StreamEvent
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Replies using:
 * 1. Local Triton Metal when preferred/available,
 * 2. OpenAI or Groq cloud keys when configured,
 * 3. Echo fallback otherwise.
 *
 * Metal model load runs asynchronously so `/health` and `/model/load/stream` can report
 * staged progress while the HTTP server is already up.
 */
class ChatService(
    val config: RuntimeConfig = RuntimeConfig(),
    initialTritonMetal: TritonMetalService? = null,
    private val cloud: CloudLlmClient = CloudLlmClient(),
    private val meter: Meter = Meter.None,
    startMetalAsync: Boolean = initialTritonMetal == null,
) : AutoCloseable {
    private val systemPrompt = "You are a helpful assistant. Answer concisely."
    private val sessions = ConcurrentHashMap<String, ArrayDeque<Pair<String, String>>>()
    private val activeJobs = ConcurrentHashMap<String, AtomicReference<Job?>>()
    private val tritonMetal = AtomicReference(initialTritonMetal)

    /** Remote identity of the loaded service, so a version change invalidates reuse. */
    private val loadedRemote = AtomicReference<ProvisionedModel?>(null)
    private val provisioner = ModelProvisioner(config.modelStore, ModelCache(ModelCache.defaultRoot()))
    private val lastModelLoadMs = AtomicReference<Long?>(null)
    private val loadGeneration = AtomicInteger(0)
    private val loadExecutor =
        Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "metal-model-loader").apply { isDaemon = true }
        }

    private val progressFlow =
        MutableStateFlow(
            when {
                initialTritonMetal != null -> {
                    ModelLoadProgress(
                        state = "ready",
                        stage = "done",
                        message = "Model `${initialTritonMetal.modelName}` ready.",
                        percent = 100,
                        modelName = initialTritonMetal.modelName,
                        totalBytes = initialTritonMetal.totalWeightBytes.takeIf { it > 0L },
                        bytesLoaded = initialTritonMetal.totalWeightBytes.takeIf { it > 0L },
                    )
                }

                else -> {
                    ModelLoadProgress(state = "idle")
                }
            },
        )

    init {
        if (startMetalAsync) {
            requestMetalLoad(
                modelName = config.snapshot().modelName.takeIf { it.isNotBlank() },
                modelRepositoryPath = config.snapshot().modelRepositoryPath,
                reason = "startup",
            )
        }
    }

    fun backendMode(): String {
        val snap = config.snapshot()
        return resolveBackend(snap).label(snap.modelName)
    }

    fun modelLoadProgress(): ModelLoadProgress = progressFlow.value

    /**
     * Emits the current snapshot, then subsequent updates until a non-loading state.
     */
    fun streamModelLoad(): Flow<ModelLoadProgress> =
        progressFlow.transformWhile { progress ->
            emit(progress)
            progress.state == "loading"
        }

    fun cancelMetalLoad(): ModelLoadProgress {
        val previous = progressFlow.value
        if (previous.state != "loading") {
            return previous
        }
        loadGeneration.incrementAndGet()
        val cancelled =
            previous.copy(
                state = "cancelled",
                message = "Load cancelled.",
                error = "Native Triton unload finishes after the in-flight call returns.",
                etaMs = null,
                stages =
                    previous.stages.map { stage ->
                        when (stage.state) {
                            "active" -> stage.copy(state = "failed")
                            "pending" -> stage.copy(state = "skipped")
                            else -> stage
                        }
                    },
            )
        publish(cancelled)
        return cancelled
    }

    fun health(): ServerHealthResponse {
        val snap = config.snapshot()
        val metal = tritonMetal.get()
        val status = metal?.status()
        val load = progressFlow.value
        val remote = loadedRemote.get()
        val available = (config.availableModels() + provisioner.cache.list().map { it.ref }).distinct()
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
            lastModelLoadMs = lastModelLoadMs.get() ?: load.lastLoadMs,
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
        if (pathChanged || modelChanged || versionChanged || backendChanged) {
            message =
                requestMetalLoad(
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
            availableModels = (config.availableModels() + provisioner.cache.list().map { it.ref }).distinct(),
            hasOpenAiKey = !snap.openAiApiKey.isNullOrBlank(),
            hasGroqKey = !snap.groqApiKey.isNullOrBlank(),
            message = message,
        )
    }

    fun clearSession(sessionId: String): Boolean {
        stopGeneration(sessionId)
        return sessions.remove(sessionId) != null
    }

    fun newSessionId(): String = "session-${UUID.randomUUID().toString().take(8)}"

    fun stopGeneration(sessionId: String) {
        activeJobs[sessionId]?.getAndSet(null)?.cancel()
    }

    fun registerJob(
        sessionId: String,
        job: Job,
    ) {
        activeJobs.getOrPut(sessionId) { AtomicReference(null) }.getAndSet(job)?.cancel()
        job.invokeOnCompletion {
            activeJobs[sessionId]?.compareAndSet(job, null)
        }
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

    /**
     * Stateless generation from an OpenAI-style message list (no session memory).
     * Used by `/v1/chat/completions` and `/v1/responses`.
     */
    suspend fun generateFromMessages(
        messages: List<Pair<String, String>>,
        maxTokens: Int = 96,
        temperature: Float = 0.2f,
    ): ChatResponse {
        val snap = config.snapshot()
        val load = progressFlow.value
        if (load.state == "loading" && wantsMetal(snap)) {
            error(load.message ?: "Local model is still loading…")
        }
        val backend = resolveBackend(snap)
        val mode = backend.label(snap.modelName)
        val system = messages.firstOrNull { it.first == "system" }?.second ?: systemPrompt
        val history = messages.filter { it.first == "user" || it.first == "assistant" }
        val lastUser =
            history.lastOrNull { it.first == "user" }?.second
                ?: error("At least one user message is required")
        val prior = if (history.lastOrNull()?.first == "user") history.dropLast(1) else history

        val started = System.nanoTime()
        val response =
            when (backend) {
                Backend.Metal -> {
                    val metal =
                        tritonMetal.get()
                            ?: error("Metal backend selected but no model is loaded.")
                    val chatMl = buildChatMlPromptFrom(system, prior, lastUser)
                    val result =
                        metal.generateWithMetrics(
                            promptOrChatMl = chatMl,
                            maxTokens = maxTokens,
                            temperature = temperature,
                            includeMetrics = true,
                        )
                    val metrics = MetricsParser.fromMetalJson(result.metricsJson, result.jniRoundTripMs)
                    config.lastMetrics = metrics
                    ChatResponse(reply = result.reply, metrics = metrics, mode = mode)
                }

                Backend.OpenAI -> {
                    val reply =
                        cloud.complete(
                            baseUrl = "https://api.openai.com/v1",
                            apiKey = snap.openAiApiKey!!,
                            model = "gpt-4o-mini",
                            systemPrompt = system,
                            history = prior,
                            userMessage = lastUser,
                        )
                    ChatResponse(reply = reply, mode = mode)
                }

                Backend.Groq -> {
                    val reply =
                        cloud.complete(
                            baseUrl = "https://api.groq.com/openai/v1",
                            apiKey = snap.groqApiKey!!,
                            model = "llama-3.1-8b-instant",
                            systemPrompt = system,
                            history = prior,
                            userMessage = lastUser,
                        )
                    ChatResponse(reply = reply, mode = mode)
                }

                Backend.Echo -> {
                    ChatResponse(reply = "(echo) You said: $lastUser", mode = mode)
                }
            }
        val promptTokens =
            response.metrics?.promptTokens
                ?: estimateTokens(messages.joinToString(" ") { it.second })
        val completionTokens =
            response.metrics?.generatedTokens
                ?: estimateTokens(response.reply)
        meter.record(
            Usage(
                backend = mode,
                model =
                    when (backend) {
                        Backend.Metal -> snap.modelName.ifBlank { metalModelName() }
                        Backend.OpenAI -> "gpt-4o-mini"
                        Backend.Groq -> "llama-3.1-8b-instant"
                        Backend.Echo -> "echo"
                    },
                promptTokens = promptTokens,
                completionTokens = completionTokens,
                latencyMs = (System.nanoTime() - started) / 1_000_000L,
            ),
        )
        return response
    }

    private fun metalModelName(): String = tritonMetal.get()?.modelName ?: "metal"

    fun metalOrNull(): TritonMetalService? = tritonMetal.get()

    fun listModelCapabilities(): List<Pair<String, String>> {
        val local = config.availableModels().map { it to config.modelCapability(it) }
        val remote =
            provisioner.cache.list().map { entry ->
                "${entry.manifest.modelId}@${entry.manifest.version}" to
                    config.modelCapability(entry.manifest.modelId, entry.repository)
            }
        return local + remote
    }

    private fun buildChatMlPromptFrom(
        system: String,
        history: List<Pair<String, String>>,
        userMessage: String,
    ): String =
        buildString {
            append("<|im_start|>system\n")
            append(system)
            append("<|im_end|>\n")
            for ((role, text) in history) {
                append("<|im_start|>").append(role).append('\n')
                append(text)
                append("<|im_end|>\n")
            }
            append("<|im_start|>user\n")
            append(userMessage)
            append("<|im_end|>\n")
            append("<|im_start|>assistant\n")
        }

    fun streamReply(
        sessionId: String,
        message: String,
    ): Flow<StreamEvent> =
        flow {
            val trimmed = message.trim()
            require(trimmed.isNotBlank()) { "Message must not be blank." }

            val snap = config.snapshot()
            val load = progressFlow.value
            if (load.state == "loading" && wantsMetal(snap)) {
                emit(
                    StreamEvent(
                        type = "error",
                        message = load.message ?: "Local model is still loading…",
                        hint = "Watch load progress, then send again.",
                        mode = "loading",
                    ),
                )
                return@flow
            }

            val backend = resolveBackend(snap)
            emit(StreamEvent(type = "status", mode = backend.label(snap.modelName)))

            val history = sessions.computeIfAbsent(sessionId) { ArrayDeque() }

            val started = System.nanoTime()
            try {
                var promptTokens = 0
                var completionTokens = 0
                var modelId =
                    when (backend) {
                        Backend.Metal -> snap.modelName.ifBlank { metalModelName() }
                        Backend.OpenAI -> "gpt-4o-mini"
                        Backend.Groq -> "llama-3.1-8b-instant"
                        Backend.Echo -> "echo"
                    }
                when (backend) {
                    Backend.Metal -> {
                        val metal =
                            tritonMetal.get()
                                ?: error("Metal backend selected but no model is loaded.")
                        val chatMl = synchronized(history) { buildChatMlPrompt(history, trimmed) }
                        val result = metal.generateWithMetrics(chatMl, includeMetrics = true)
                        currentCoroutineContext().ensureActive()
                        val metrics = MetricsParser.fromMetalJson(result.metricsJson, result.jniRoundTripMs)
                        config.lastMetrics = metrics
                        promptTokens = metrics.promptTokens ?: estimateTokens(trimmed)
                        completionTokens = metrics.generatedTokens ?: estimateTokens(result.reply)
                        modelId = metal.modelName
                        emitChunks(result.reply)
                        emit(StreamEvent(type = "metrics", metrics = metrics))
                        synchronized(history) { appendTurn(history, trimmed, result.reply) }
                    }

                    Backend.OpenAI -> {
                        val reply =
                            cloud.complete(
                                baseUrl = "https://api.openai.com/v1",
                                apiKey = snap.openAiApiKey!!,
                                model = "gpt-4o-mini",
                                systemPrompt = systemPrompt,
                                history = synchronized(history) { history.toList() },
                                userMessage = trimmed,
                            )
                        currentCoroutineContext().ensureActive()
                        promptTokens = estimateTokens(trimmed)
                        completionTokens = estimateTokens(reply)
                        emitChunks(reply)
                        synchronized(history) { appendTurn(history, trimmed, reply) }
                    }

                    Backend.Groq -> {
                        val reply =
                            cloud.complete(
                                baseUrl = "https://api.groq.com/openai/v1",
                                apiKey = snap.groqApiKey!!,
                                model = "llama-3.1-8b-instant",
                                systemPrompt = systemPrompt,
                                history = synchronized(history) { history.toList() },
                                userMessage = trimmed,
                            )
                        currentCoroutineContext().ensureActive()
                        promptTokens = estimateTokens(trimmed)
                        completionTokens = estimateTokens(reply)
                        emitChunks(reply)
                        synchronized(history) { appendTurn(history, trimmed, reply) }
                    }

                    Backend.Echo -> {
                        val reply = "(echo) You said: $trimmed"
                        promptTokens = estimateTokens(trimmed)
                        completionTokens = estimateTokens(reply)
                        emitChunks(reply)
                        synchronized(history) { appendTurn(history, trimmed, reply) }
                    }
                }
                meter.record(
                    Usage(
                        backend = backend.label(snap.modelName),
                        model = modelId,
                        promptTokens = promptTokens,
                        completionTokens = completionTokens,
                        latencyMs = (System.nanoTime() - started) / 1_000_000L,
                    ),
                )
                emit(StreamEvent(type = "done"))
            } catch (_: CancellationException) {
                emit(
                    StreamEvent(
                        type = "error",
                        message = "Generation stopped.",
                        hint = "Send a new message whenever you're ready.",
                    ),
                )
            } catch (error: Exception) {
                val (msg, hint) = ConnectionHints.forThrowable(error)
                emit(StreamEvent(type = "error", message = msg, hint = hint))
            }
        }.onCompletion { /* job cleanup via registerJob */ }

    private suspend fun kotlinx.coroutines.flow.FlowCollector<StreamEvent>.emitChunks(text: String) {
        if (text.isEmpty()) {
            emit(StreamEvent(type = "token", text = ""))
            return
        }
        var i = 0
        while (i < text.length) {
            currentCoroutineContext().ensureActive()
            val end = nextChunkEnd(text, i)
            emit(StreamEvent(type = "token", text = text.substring(i, end)))
            i = end
        }
    }

    private fun nextChunkEnd(
        text: String,
        start: Int,
    ): Int {
        val soft = minOf(start + 16, text.length)
        if (soft == text.length) return soft
        val space = text.indexOf(' ', soft)
        return if (space in soft until minOf(soft + 24, text.length)) space + 1 else soft
    }

    private fun appendTurn(
        history: ArrayDeque<Pair<String, String>>,
        user: String,
        assistant: String,
    ) {
        history.addLast("user" to user)
        history.addLast("assistant" to assistant)
        while (history.size > 12) history.removeFirst()
    }

    private fun buildChatMlPrompt(
        history: Iterable<Pair<String, String>>,
        userMessage: String,
    ): String =
        buildString {
            append("<|im_start|>system\n")
            append(systemPrompt)
            append("<|im_end|>\n")
            for ((role, text) in history) {
                append("<|im_start|>").append(role).append('\n')
                append(text)
                append("<|im_end|>\n")
            }
            append("<|im_start|>user\n")
            append(userMessage)
            append("<|im_end|>\n")
            append("<|im_start|>assistant\n")
        }

    private fun wantsMetal(snap: RuntimeConfig.State): Boolean =
        snap.preferredBackend == PreferredBackend.Auto ||
            snap.preferredBackend == PreferredBackend.TritonMetal

    private fun resolveBackend(snap: RuntimeConfig.State): Backend {
        fun metalOk() = tritonMetal.get() != null

        fun openAiOk() = !snap.openAiApiKey.isNullOrBlank()

        fun groqOk() = !snap.groqApiKey.isNullOrBlank()

        return when (snap.preferredBackend) {
            PreferredBackend.TritonMetal -> {
                if (metalOk()) Backend.Metal else Backend.Echo
            }

            PreferredBackend.OpenAI -> {
                if (openAiOk()) Backend.OpenAI else Backend.Echo
            }

            PreferredBackend.Groq -> {
                if (groqOk()) Backend.Groq else Backend.Echo
            }

            PreferredBackend.Echo -> {
                Backend.Echo
            }

            PreferredBackend.Auto -> {
                when {
                    metalOk() -> Backend.Metal
                    openAiOk() -> Backend.OpenAI
                    groqOk() -> Backend.Groq
                    else -> Backend.Echo
                }
            }
        }
    }

    private fun publish(progress: ModelLoadProgress) {
        progressFlow.value = progress
    }

    private fun requestMetalLoad(
        modelName: String?,
        modelRepositoryPath: String?,
        reason: String,
    ): String {
        val snap = config.snapshot()
        if (!wantsMetal(snap)) {
            loadGeneration.incrementAndGet()
            tritonMetal.getAndSet(null)?.close()
            loadedRemote.set(null)
            publish(
                ModelLoadProgress(
                    state = "skipped",
                    stage = "done",
                    message = "Cloud/echo backend selected; local Metal unloaded.",
                    percent = 100,
                ),
            )
            return "Cloud/echo backend selected; local Metal unloaded."
        }

        val repo =
            java.nio.file.Path
                .of(modelRepositoryPath ?: config.modelRoot().toString())
                .toAbsolutePath()
                .normalize()
                .toString()
        val targetName = modelName?.takeIf { it.isNotBlank() }
        val requestedVersion = snap.modelVersion
        val current = tritonMetal.get()
        val currentMatchesVersion = requestedVersion == null || loadedRemote.get()?.version == requestedVersion
        if (
            current != null &&
            (targetName == null || current.modelName == targetName) &&
            current.repositoryPath == repo &&
            currentMatchesVersion &&
            progressFlow.value.state == "ready"
        ) {
            return "Using local model `${current.modelName}` from $repo."
        }

        val generation = loadGeneration.incrementAndGet()
        val displayName = targetName ?: current?.modelName ?: "model"
        val builder = ModelLoadProgressBuilder(targetName ?: displayName)
        publish(
            builder.applyUpdate(
                TritonLoadUpdate(
                    stage = "resolve",
                    message = "Starting load of `$displayName`…",
                    percent = 1,
                ),
            ),
        )

        loadExecutor.execute {
            if (generation != loadGeneration.get()) return@execute
            val previous = tritonMetal.getAndSet(null)
            previous?.close()
            loadedRemote.set(null)

            // Remote provisioning happens in the resolve stage, before Triton sees any path.
            val provisioned =
                try {
                    provisioner.provision(
                        localRepository =
                            java.nio.file.Path
                                .of(repo),
                        modelName = targetName,
                        version = requestedVersion,
                        allowDownload = reason != "startup",
                        onProgress = { update ->
                            if (generation == loadGeneration.get()) publish(builder.applyUpdate(update))
                        },
                        cancelled = { generation != loadGeneration.get() },
                    )
                } catch (t: Throwable) {
                    if (generation == loadGeneration.get()) {
                        builder.error = t.message ?: "Model provisioning failed."
                        publish(
                            builder.snapshot(
                                state = "failed",
                                overrideMessage = builder.error,
                                lastLoadMs = builder.elapsedMs(),
                            ),
                        )
                    }
                    return@execute
                }
            if (provisioned != null) {
                if (generation != loadGeneration.get()) return@execute
                loadedRemote.set(provisioned)
            }
            val effectiveRepo =
                (
                    provisioned?.repository ?: java.nio.file.Path
                        .of(repo)
                ).toAbsolutePath().toString()
            val effectiveName = provisioned?.modelName ?: targetName
            val created =
                TritonMetalService.tryCreateFromEnvironment(
                    explicitModelRepo = effectiveRepo,
                    modelName = effectiveName,
                    onProgress =
                        TritonLoadProgress { update ->
                            if (generation != loadGeneration.get()) return@TritonLoadProgress
                            publish(builder.applyUpdate(update).copy(modelName = targetName ?: builder.snapshot("loading").modelName))
                        },
                )
            if (generation != loadGeneration.get()) {
                created?.close()
                return@execute
            }
            if (created == null) {
                builder.error = builder.snapshot("failed").message
                publish(
                    builder.snapshot(
                        state = "failed",
                        overrideMessage = builder.error ?: "Could not load local model from $repo.",
                        lastLoadMs = builder.elapsedMs(),
                    ),
                )
                return@execute
            }

            // Warmup before advertising ready so first user Send is not a cold hitch.
            publish(
                builder
                    .applyUpdate(
                        TritonLoadUpdate(
                            stage = "warmup",
                            message = "Warming up `${created.modelName}`…",
                            percent = 95,
                            totalBytes = created.totalWeightBytes.takeIf { it > 0L },
                            bytesLoaded = created.totalWeightBytes.takeIf { it > 0L },
                        ),
                    ).copy(modelName = created.modelName),
            )
            try {
                runBlocking {
                    created.generateWithMetrics(
                        promptOrChatMl = "<|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n",
                        maxTokens = 1,
                        temperature = 0.0f,
                        includeMetrics = false,
                    )
                }
            } catch (t: Throwable) {
                created.close()
                if (generation != loadGeneration.get()) return@execute
                builder.error = t.message ?: "Warmup inference failed."
                publish(
                    builder
                        .snapshot(
                            state = "failed",
                            overrideMessage = "Model loaded but warmup failed.",
                            lastLoadMs = builder.elapsedMs(),
                        ).copy(modelName = created.modelName),
                )
                return@execute
            }

            if (generation != loadGeneration.get()) {
                created.close()
                return@execute
            }
            tritonMetal.set(created)
            val elapsed = builder.elapsedMs()
            lastModelLoadMs.set(elapsed)
            publish(
                builder
                    .snapshot(
                        state = "ready",
                        overrideMessage = "Model `${created.modelName}` ready.",
                        lastLoadMs = elapsed,
                    ).copy(
                        modelName = created.modelName,
                        totalBytes = created.totalWeightBytes.takeIf { it > 0L },
                        bytesLoaded = created.totalWeightBytes.takeIf { it > 0L },
                        percent = 100,
                    ),
            )
        }

        return when (reason) {
            "settings" -> "Loading local Metal model `$displayName`…"
            else -> "Loading local Metal model…"
        }
    }

    override fun close() {
        loadGeneration.incrementAndGet()
        sessions.keys.forEach { stopGeneration(it) }
        loadExecutor.shutdownNow()
        tritonMetal.getAndSet(null)?.close()
        loadedRemote.set(null)
        cloud.close()
    }

    private enum class Backend {
        Metal,
        OpenAI,
        Groq,
        Echo,
        ;

        fun label(modelName: String): String =
            when (this) {
                Metal -> "triton-metal ($modelName)"
                OpenAI -> "openai"
                Groq -> "groq"
                Echo -> "echo"
            }
    }
}
