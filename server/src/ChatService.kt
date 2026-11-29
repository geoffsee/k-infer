package org.gsio.kkt.server

import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.onCompletion
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ConnectionHints
import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.RuntimeSettingsResponse
import org.gsio.kkt.ServerHealthResponse
import org.gsio.kkt.StreamEvent

/**
 * Replies using:
 * 1. Local Triton Metal when preferred/available,
 * 2. OpenAI or Groq cloud keys when configured,
 * 3. Echo fallback otherwise.
 */
class ChatService(
    val config: RuntimeConfig = RuntimeConfig(),
    private var tritonMetal: TritonMetalService? = null,
    private val cloud: CloudLlmClient = CloudLlmClient(),
) : AutoCloseable {

    private val systemPrompt = "You are a helpful assistant. Answer concisely."
    private val sessions = ConcurrentHashMap<String, ArrayDeque<Pair<String, String>>>()
    private val activeJobs = ConcurrentHashMap<String, AtomicReference<Job?>>()

    fun backendMode(): String {
        val snap = config.snapshot()
        return resolveBackend(snap).label(snap.modelName)
    }

    fun health(): ServerHealthResponse {
        val snap = config.snapshot()
        val status = tritonMetal?.status()
        val available = config.availableModels()
        return ServerHealthResponse(
            mode = backendMode(),
            tritonApiVersion = status?.apiVersion,
            serverReady = status?.serverReady ?: true,
            modelName = status?.modelName ?: snap.modelName.takeIf { tritonMetal != null },
            modelReady = status?.modelReady,
            availableModels = available,
            selectedModel = snap.modelName,
            modelRepositoryPath = config.modelRoot().toString(),
            preferredBackend = snap.preferredBackend.wireName(),
            hasOpenAiKey = !snap.openAiApiKey.isNullOrBlank(),
            hasGroqKey = !snap.groqApiKey.isNullOrBlank(),
            lastMetrics = config.lastMetrics,
            setupHints = ConnectionHints.setupHints(
                hasMetalBackend = config.hasMetalBackend(),
                hasModelWeights = config.hasModelWeights(snap.modelName),
                hasOpenAi = !snap.openAiApiKey.isNullOrBlank(),
                hasGroq = !snap.groqApiKey.isNullOrBlank(),
                isAppleSilicon = config.isAppleSilicon(),
            ),
        )
    }

    fun applySettings(request: RuntimeSettingsRequest): RuntimeSettingsResponse {
        val previous = config.snapshot()
        val snap = config.apply(request)
        val pathChanged = snap.modelRepositoryPath != previous.modelRepositoryPath
        val modelChanged = snap.modelName != previous.modelName
        var message: String? = null
        if (pathChanged || modelChanged || request.preferredBackend != null) {
            message = reloadTritonIfNeeded(snap.modelName, snap.modelRepositoryPath)
        }
        return RuntimeSettingsResponse(
            mode = backendMode(),
            preferredBackend = snap.preferredBackend.wireName(),
            selectedModel = snap.modelName,
            modelRepositoryPath = config.modelRoot().toString(),
            availableModels = config.availableModels(),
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

    fun registerJob(sessionId: String, job: Job) {
        activeJobs.getOrPut(sessionId) { AtomicReference(null) }.getAndSet(job)?.cancel()
        job.invokeOnCompletion {
            activeJobs[sessionId]?.compareAndSet(job, null)
        }
    }

    suspend fun reply(sessionId: String, message: String): ChatResponse {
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

    fun streamReply(sessionId: String, message: String): Flow<StreamEvent> = flow {
        val trimmed = message.trim()
        require(trimmed.isNotBlank()) { "Message must not be blank." }

        val snap = config.snapshot()
        val backend = resolveBackend(snap)
        emit(StreamEvent(type = "status", mode = backend.label(snap.modelName)))

        val history = sessions.computeIfAbsent(sessionId) { ArrayDeque() }

        try {
            when (backend) {
                Backend.Metal -> {
                    val chatMl = synchronized(history) { buildChatMlPrompt(history, trimmed) }
                    val result = tritonMetal!!.generateWithMetrics(chatMl, includeMetrics = true)
                    currentCoroutineContext().ensureActive()
                    val metrics = MetricsParser.fromMetalJson(result.metricsJson, result.jniRoundTripMs)
                    config.lastMetrics = metrics
                    emitChunks(result.reply)
                    emit(StreamEvent(type = "metrics", metrics = metrics))
                    synchronized(history) { appendTurn(history, trimmed, result.reply) }
                }

                Backend.OpenAI -> {
                    val reply = cloud.complete(
                        baseUrl = "https://api.openai.com/v1",
                        apiKey = snap.openAiApiKey!!,
                        model = "gpt-4o-mini",
                        systemPrompt = systemPrompt,
                        history = synchronized(history) { history.toList() },
                        userMessage = trimmed,
                    )
                    currentCoroutineContext().ensureActive()
                    emitChunks(reply)
                    synchronized(history) { appendTurn(history, trimmed, reply) }
                }

                Backend.Groq -> {
                    val reply = cloud.complete(
                        baseUrl = "https://api.groq.com/openai/v1",
                        apiKey = snap.groqApiKey!!,
                        model = "llama-3.1-8b-instant",
                        systemPrompt = systemPrompt,
                        history = synchronized(history) { history.toList() },
                        userMessage = trimmed,
                    )
                    currentCoroutineContext().ensureActive()
                    emitChunks(reply)
                    synchronized(history) { appendTurn(history, trimmed, reply) }
                }

                Backend.Echo -> {
                    val reply = "(echo) You said: $trimmed"
                    emitChunks(reply)
                    synchronized(history) { appendTurn(history, trimmed, reply) }
                }
            }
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

    private fun nextChunkEnd(text: String, start: Int): Int {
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
    ): String = buildString {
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

    private fun resolveBackend(snap: RuntimeConfig.State): Backend {
        fun metalOk() = tritonMetal != null
        fun openAiOk() = !snap.openAiApiKey.isNullOrBlank()
        fun groqOk() = !snap.groqApiKey.isNullOrBlank()

        return when (snap.preferredBackend) {
            PreferredBackend.TritonMetal -> if (metalOk()) Backend.Metal else Backend.Echo
            PreferredBackend.OpenAI -> if (openAiOk()) Backend.OpenAI else Backend.Echo
            PreferredBackend.Groq -> if (groqOk()) Backend.Groq else Backend.Echo
            PreferredBackend.Echo -> Backend.Echo
            PreferredBackend.Auto -> when {
                metalOk() -> Backend.Metal
                openAiOk() -> Backend.OpenAI
                groqOk() -> Backend.Groq
                else -> Backend.Echo
            }
        }
    }

    private fun reloadTritonIfNeeded(modelName: String, modelRepositoryPath: String?): String? {
        val wantMetal = config.snapshot().preferredBackend.let {
            it == PreferredBackend.Auto || it == PreferredBackend.TritonMetal
        }
        if (!wantMetal) {
            tritonMetal?.close()
            tritonMetal = null
            return "Cloud/echo backend selected; local Metal unloaded."
        }
        val repo = java.nio.file.Path.of(modelRepositoryPath ?: config.modelRoot().toString())
            .toAbsolutePath().normalize().toString()
        val already = tritonMetal?.modelName == modelName && tritonMetal?.repositoryPath == repo
        if (already) {
            return "Using local model `$modelName` from $repo."
        }
        tritonMetal?.close()
        tritonMetal = TritonMetalService.tryCreateFromEnvironment(
            explicitModelRepo = repo,
            modelName = modelName,
        )
        return if (tritonMetal != null) {
            "Loaded local Metal model `$modelName` from $repo."
        } else {
            "Could not load Metal model `$modelName` from $repo. " +
                "Point Settings → Model repository at a Triton model repo " +
                "(dirs with config.pbtxt)."
        }
    }

    override fun close() {
        sessions.keys.forEach { stopGeneration(it) }
        tritonMetal?.close()
        cloud.close()
    }

    private enum class Backend {
        Metal, OpenAI, Groq, Echo;

        fun label(modelName: String): String = when (this) {
            Metal -> "triton-metal ($modelName)"
            OpenAI -> "openai"
            Groq -> "groq"
            Echo -> "echo"
        }
    }
}
