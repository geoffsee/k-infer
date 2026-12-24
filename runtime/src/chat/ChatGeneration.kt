package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.gsio.kkt.ChatParameters
import org.gsio.kkt.ChatResponse
import org.gsio.kkt.ConnectionHints
import org.gsio.kkt.StreamEvent

private const val GATEWAY_TEMPERATURE = 0.2

internal class ChatGeneration(
    private val config: RuntimeConfig,
    private val loader: MetalModelLoader,
    private val cloud: CloudLlmClient,
    private val meter: Meter,
    private val sessions: ChatSessionState,
) : AutoCloseable {
    private val gateway = config.gateway?.let { GatewayChat(it) }

    override fun close() {
        gateway?.close()
    }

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
        val backend =
            when {
                leased != null -> ChatBackend.Metal
                explicitEcho -> ChatBackend.Echo
                else -> ChatBackend.resolve(snap, metalAvailable = false, gatewayAvailable = gateway != null)
            }
        val localModel = leased?.ref
        val started = System.nanoTime()
        val response =
            if (leased != null) {
                metalReply(input, leased, enableThinking)
            } else {
                generate(backend, snap, input)
            }
        response.metrics?.let { config.lastMetrics = it }
        val meteredModel =
            if (backend == ChatBackend.Echo) {
                requestedModel?.takeIf { it.isNotBlank() } ?: "echo"
            } else {
                localModel ?: modelIdFor(backend, snap.modelName.ifBlank { "metal" })
            }
        record(
            response,
            meteredModel,
            messages.joinToString(" ") { it.second },
            started,
        )
        return GeneratedReply(response, localModel)
    }

    // Streaming is a user-facing error boundary; provider/JNI exceptions become actionable events.
    @Suppress("TooGenericExceptionCaught")
    fun streamReply(
        sessionId: String,
        message: String,
        defaultLocalModel: () -> String? = { null },
        parameters: ChatParameters? = null,
        generateLocal: suspend (String, ChatInput) -> ChatResponse = { _, _ -> error("No local inference route") },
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
            val localModel = defaultLocalModel()
            val backend = ChatBackend.resolve(snap, metalAvailable = localModel != null, gatewayAvailable = gateway != null)
            val model = modelIdFor(backend, localModel ?: snap.modelName)
            emit(StreamEvent(type = "status", mode = backend.label(model), modelName = model))
            val history = sessions.history(sessionId)
            val started = System.nanoTime()
            try {
                val input =
                    ChatInput(
                        system = parameters?.systemPrompt?.takeIf { it.isNotBlank() } ?: SYSTEM_PROMPT,
                        history = synchronized(history) { history.toList() },
                        user = trimmed,
                        maxTokens = parameters?.maxTokens ?: 96,
                        temperature = parameters?.temperature?.toFloat() ?: 0.0f,
                    )
                val response = if (localModel == null) generate(backend, snap, input, parameters) else generateLocal(localModel, input)
                if (backend != ChatBackend.Echo) currentCoroutineContext().ensureActive()
                response.metrics?.let { config.lastMetrics = it }
                emitChunks(response.reply)
                response.metrics?.let { emit(StreamEvent(type = "metrics", metrics = it)) }
                synchronized(history) { appendTurn(history, trimmed, response.reply) }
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
        parameters: ChatParameters? = null,
    ): ChatResponse {
        val mode = backend.label(snap.modelName)
        return when (backend) {
            ChatBackend.Metal -> {
                error("Local inference requires a model lease")
            }

            ChatBackend.OpenAI, ChatBackend.Groq -> {
                ChatResponse(reply = cloudReply(backend, snap, input, parameters), mode = mode)
            }

            ChatBackend.Gateway -> {
                ChatResponse(reply = gatewayReply(input, parameters), mode = mode)
            }

            ChatBackend.Echo -> {
                ChatResponse(reply = "(echo) You said: ${input.user}", mode = mode)
            }
        }
    }

    suspend fun metalReply(
        input: ChatInput,
        leased: LeasedModel,
        enableThinking: Boolean = true,
    ): ChatResponse {
        val result =
            leased.service.generateWithMetricsUnderLease(
                promptOrChatMl = buildChatMlPrompt(input, enableThinking),
                maxTokens = input.maxTokens,
                temperature = input.temperature,
                includeMetrics = true,
                selected = leased,
            )
        val metrics = MetricsParser.fromMetalJson(result.metricsJson, result.jniRoundTripMs)
        return ChatResponse(reply = result.reply, metrics = metrics, mode = ChatBackend.Metal.label(leased.ref))
    }

    private suspend fun cloudReply(
        backend: ChatBackend,
        snap: RuntimeConfig.State,
        input: ChatInput,
        parameters: ChatParameters?,
    ): String =
        cloud.complete(
            baseUrl = if (backend == ChatBackend.OpenAI) "https://api.openai.com/v1" else "https://api.groq.com/openai/v1",
            apiKey = if (backend == ChatBackend.OpenAI) snap.openAiApiKey!! else snap.groqApiKey!!,
            model = backend.modelId(""),
            systemPrompt = input.system,
            history = input.history,
            userMessage = input.user,
            temperature = parameters?.temperature ?: 0.2,
            maxTokens = parameters?.maxTokens,
        )

    private fun modelIdFor(
        backend: ChatBackend,
        localModel: String,
    ): String = gateway?.takeIf { backend == ChatBackend.Gateway }?.config?.model ?: backend.modelId(localModel)

    private suspend fun gatewayReply(
        input: ChatInput,
        parameters: ChatParameters?,
    ): String =
        checkNotNull(gateway) { "The gateway is not configured" }
            .complete(input, parameters?.temperature ?: GATEWAY_TEMPERATURE, parameters?.maxTokens)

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
