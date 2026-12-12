package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ConnectionHints
import org.gsio.kkt.StreamEvent

internal class ChatGeneration(
    private val config: RuntimeConfig,
    private val loader: MetalModelLoader,
    private val cloud: CloudLlmClient,
    private val meter: Meter,
    private val sessions: ChatSessionState,
) {
    /**
     * Generates with [leased] when the caller already holds a lease on a local model, so the
     * reply and its metering name that model even if the selection changes meanwhile.
     */
    suspend fun generateFromMessages(
        messages: List<Pair<String, String>>,
        input: ChatInput,
        leased: LeasedModel? = null,
        requestedModel: String? = null,
        enableThinking: Boolean = true,
    ): GeneratedReply {
        val snap = config.snapshot()
        val explicitEcho = requestedModel?.trim() == ECHO_MODEL_ID
        if (leased == null && !explicitEcho) loadingMessage(snap)?.let { error(it) }
        val backend = selectBackend(snap, leased, explicitEcho)
        val metal =
            leased?.service ?: if (backend == ChatBackend.Metal) {
                loader.tritonMetal.get() ?: error("Metal backend selected but no model is loaded.")
            } else {
                null
            }
        val localModel = leased?.ref ?: metal?.modelName
        val started = System.nanoTime()
        val response =
            if (metal != null) {
                metalReply(metal, input, backend.label(localModel ?: snap.modelName), leased, enableThinking)
            } else {
                generate(backend, snap, input)
            }
        response.metrics?.let { config.lastMetrics = it }
        val meteredModel =
            if (backend == ChatBackend.Echo) {
                requestedModel?.takeIf { it.isNotBlank() } ?: "echo"
            } else {
                localModel ?: backend.modelId(snap.modelName.ifBlank { "metal" })
            }
        record(
            response,
            meteredModel,
            messages.joinToString(" ") { it.second },
            started,
        )
        return GeneratedReply(response, localModel)
    }

    private fun selectBackend(
        snap: RuntimeConfig.State,
        leased: LeasedModel?,
        explicitEcho: Boolean,
    ): ChatBackend =
        when {
            leased != null -> ChatBackend.Metal

            // The reserved echo id is a backend selection, not a name for the loaded model.
            explicitEcho -> ChatBackend.Echo

            else -> ChatBackend.resolve(snap, loader.tritonMetal.get() != null)
        }

    // Streaming is a user-facing error boundary; provider/JNI exceptions become actionable events.
    @Suppress("TooGenericExceptionCaught")
    fun streamReply(
        sessionId: String,
        message: String,
    ): Flow<StreamEvent> =
        flow {
            val trimmed = message.trim()
            require(trimmed.isNotBlank()) { "Message must not be blank." }
            val snap = config.snapshot()
            val loading = loadingMessage(snap)
            if (loading != null) {
                emit(StreamEvent("error", message = loading, hint = "Watch load progress, then send again.", mode = "loading"))
                return@flow
            }
            val backend = ChatBackend.resolve(snap, loader.tritonMetal.get() != null)
            emit(StreamEvent(type = "status", mode = backend.label(snap.modelName)))
            val history = sessions.history(sessionId)
            val started = System.nanoTime()
            try {
                val input = ChatInput(SYSTEM_PROMPT, synchronized(history) { history.toList() }, trimmed, temperature = 0.0f)
                val response = generate(backend, snap, input)
                if (backend != ChatBackend.Echo) currentCoroutineContext().ensureActive()
                response.metrics?.let { config.lastMetrics = it }
                emitChunks(response.reply)
                response.metrics?.let { emit(StreamEvent(type = "metrics", metrics = it)) }
                synchronized(history) { appendTurn(history, trimmed, response.reply) }
                val model = backend.modelId(loader.tritonMetal.get()?.modelName ?: snap.modelName.ifBlank { "metal" })
                record(response, model, trimmed, started)
                emit(StreamEvent(type = "done"))
            } catch (_: CancellationException) {
                emit(StreamEvent(type = "error", message = "Generation stopped.", hint = "Send a new message whenever you're ready."))
            } catch (error: Exception) {
                val (msg, hint) = ConnectionHints.forThrowable(error)
                emit(StreamEvent(type = "error", message = msg, hint = hint))
            }
        }

    private fun loadingMessage(snap: RuntimeConfig.State): String? {
        val load = loader.modelLoadProgress()
        return if (load.state == "loading" && wantsMetal(snap)) load.message ?: "Local model is still loading…" else null
    }

    private suspend fun generate(
        backend: ChatBackend,
        snap: RuntimeConfig.State,
        input: ChatInput,
    ): ChatResponse {
        val mode = backend.label(snap.modelName)
        return when (backend) {
            ChatBackend.Metal -> {
                metalReply(
                    loader.tritonMetal.get() ?: error("Metal backend selected but no model is loaded."),
                    input,
                    mode,
                )
            }

            ChatBackend.OpenAI, ChatBackend.Groq -> {
                ChatResponse(reply = cloudReply(backend, snap, input), mode = mode)
            }

            ChatBackend.Echo -> {
                ChatResponse(reply = "(echo) You said: ${input.user}", mode = mode)
            }
        }
    }

    private suspend fun metalReply(
        metal: TritonMetalService,
        input: ChatInput,
        mode: String,
        leased: LeasedModel? = null,
        enableThinking: Boolean = true,
    ): ChatResponse {
        val result =
            metal.generateWithMetricsUnderLease(
                promptOrChatMl = buildChatMlPrompt(input, enableThinking),
                maxTokens = input.maxTokens,
                temperature = input.temperature,
                includeMetrics = true,
                selected = leased,
            )
        val metrics = MetricsParser.fromMetalJson(result.metricsJson, result.jniRoundTripMs)
        return ChatResponse(reply = result.reply, metrics = metrics, mode = mode)
    }

    private suspend fun cloudReply(
        backend: ChatBackend,
        snap: RuntimeConfig.State,
        input: ChatInput,
    ): String =
        cloud.complete(
            baseUrl = if (backend == ChatBackend.OpenAI) "https://api.openai.com/v1" else "https://api.groq.com/openai/v1",
            apiKey = if (backend == ChatBackend.OpenAI) snap.openAiApiKey!! else snap.groqApiKey!!,
            model = backend.modelId(""),
            systemPrompt = input.system,
            history = input.history,
            userMessage = input.user,
        )

    private fun record(
        response: ChatResponse,
        model: String,
        prompt: String,
        started: Long,
    ) {
        meter.record(
            Usage(
                backend = checkNotNull(response.mode),
                model = model,
                promptTokens = response.metrics?.promptTokens ?: estimateTokens(prompt),
                completionTokens = response.metrics?.generatedTokens ?: estimateTokens(response.reply),
                latencyMs = (System.nanoTime() - started) / NANOS_PER_MILLISECOND,
            ),
        )
    }
}

/** A reply plus the local model that generated it; null for cloud and echo replies. */
internal data class GeneratedReply(
    val response: ChatResponse,
    val localModel: String?,
)

/** A model instance paired with the generation lease already acquired by its caller. */
internal data class LeasedModel(
    val service: TritonMetalService,
    val lease: LeaseGate.Lease,
    val model: TritonModel,
    val ref: String,
)

private const val NANOS_PER_MILLISECOND = 1_000_000L
