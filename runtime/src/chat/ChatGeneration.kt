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
    suspend fun generateFromMessages(
        messages: List<Pair<String, String>>,
        maxTokens: Int,
        temperature: Float,
    ): ChatResponse {
        val snap = config.snapshot()
        loadingMessage(snap)?.let { error(it) }
        val backend = ChatBackend.resolve(snap, loader.tritonMetal.get() != null)
        val input = ChatInput.fromMessages(messages, maxTokens, temperature)
        val started = System.nanoTime()
        val response = generate(backend, snap, input)
        response.metrics?.let { config.lastMetrics = it }
        record(
            response,
            backend.modelId(snap.modelName.ifBlank { loader.tritonMetal.get()?.modelName ?: "metal" }),
            messages.joinToString(" ") { it.second },
            started,
        )
        return response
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
            ChatBackend.Metal -> metalReply(input, mode)
            ChatBackend.OpenAI, ChatBackend.Groq -> ChatResponse(reply = cloudReply(backend, snap, input), mode = mode)
            ChatBackend.Echo -> ChatResponse(reply = "(echo) You said: ${input.user}", mode = mode)
        }
    }

    private suspend fun metalReply(
        input: ChatInput,
        mode: String,
    ): ChatResponse {
        val metal = loader.tritonMetal.get() ?: error("Metal backend selected but no model is loaded.")
        val result =
            metal.generateWithMetrics(
                promptOrChatMl = buildChatMlPrompt(input),
                maxTokens = input.maxTokens,
                temperature = input.temperature,
                includeMetrics = true,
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

private const val NANOS_PER_MILLISECOND = 1_000_000L
