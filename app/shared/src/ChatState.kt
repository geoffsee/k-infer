package org.gsio.kkt

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

internal class ChatState(
    private val chatClient: ChatClient,
    private val scope: CoroutineScope,
) {
    private val history = ChatHistory()
    var fields by mutableStateOf(ParameterFields())
    val supportsParameters get() = health?.let { it.supportsChatParameters || it.mode.startsWith("triton") } == true
    val validParameters get() = fields.valid && (fields.parameters == null || supportsParameters)

    var messages by mutableStateOf(listOf<ChatMessage>())
    var draft by mutableStateOf("")
    var sending by mutableStateOf(false)
    var sessionId by mutableStateOf(newSessionId())
    var health by mutableStateOf<ServerHealthResponse?>(null)
    var liveLoad by mutableStateOf<ModelLoadProgress?>(null)
    var lastMetrics by mutableStateOf<GenerationMetrics?>(null)
    var statusNote by mutableStateOf("Connecting…")
    var showSettings by mutableStateOf(false)
    var modelMenuOpen by mutableStateOf(false)
    var listedModels by mutableStateOf(emptyList<OpenAiModel>())
    var streamJob by mutableStateOf<Job?>(null)
    var loadStreamEpoch by mutableStateOf(0)

    // Network failures span transport and deserialization exception types.
    @Suppress("TooGenericExceptionCaught")
    suspend fun refreshHealth() {
        try {
            val wasLoading = liveLoad?.state == "loading"
            val h = chatClient.health()
            health = h
            lastMetrics = h.lastMetrics ?: lastMetrics
            val load = h.modelLoad
            liveLoad = load
            statusNote = healthStatus(h)
            if (load?.state == "loading" && !wasLoading) {
                loadStreamEpoch += 1
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            val (msg, hint) = ConnectionHints.forThrowable(error, chatClient.baseUrl)
            health = null
            statusNote = "$msg — $hint"
        }
    }

    fun newChat() {
        streamJob?.cancel()
        streamJob = null
        scope.launch {
            runCatching { chatClient.clearSession(sessionId) }
            sessionId = newSessionId()
            messages = emptyList()
            history.reset()
            fields = ParameterFields()
            sending = false
            refreshHealth()
        }
    }

    fun stop() {
        streamJob?.cancel()
        streamJob = null
        scope.launch {
            runCatching { chatClient.stop(sessionId) }
            sending = false
            messages =
                messages.mapIndexed { index, message ->
                    if (index == messages.lastIndex && message.streaming) {
                        message.copy(streaming = false, text = message.text.ifBlank { "(stopped)" })
                    } else {
                        message
                    }
                }
        }
    }

    fun send() {
        val text = draft.trim()
        if (text.isEmpty() || sending || !validParameters) return
        draft = ""
        val options = fields.parameters
        val completion = history.completion(chatClient.baseUrl, health, options, text)
        val events = if (completion == null) chatClient.stream(sessionId, text, options) else chatClient.complete(completion)
        val reply = StreamingReply(health?.modelName ?: health?.selectedModel)
        messages = messages + ChatMessage(ChatRole.User, text) + reply.message
        sending = true
        streamJob?.cancel()
        streamJob =
            scope.launch {
                try {
                    var failed = false
                    events.collect { event ->
                        if (event.type == "error") failed = true
                        accept(event, reply)
                        if (!failed && event.type == "done") history.record(text, reply.assembled)
                    }
                } finally {
                    sending = false
                    streamJob = null
                    refreshHealth()
                }
            }
    }

    private fun accept(
        event: StreamEvent,
        reply: StreamingReply,
    ) {
        if (event.type == "status") {
            statusNote = "Backend: ${event.mode ?: health?.mode ?: "…"}"
        }
        if (event.type == "metrics") lastMetrics = event.metrics
        reply.accept(event, reply.message.metrics ?: event.metrics)?.let { messages = messages.dropLast(1) + it }
    }

    suspend fun watchModelLoad() {
        if (liveLoad?.state != "loading" && health?.modelLoad?.state != "loading") return
        chatClient.modelLoadStream().collect { update ->
            liveLoad = update
            health = health?.copy(modelLoad = update)
            statusNote = update.message ?: statusNote
            if (update.state != "loading") refreshHealth()
        }
    }

    fun openModelMenu() {
        modelMenuOpen = true
        scope.launch {
            runCatching { chatClient.models() }
                .onSuccess { listedModels = it.data.filter { model -> model.id != "echo" } }
                .onFailure { statusNote = "Could not refresh model list: ${it.message}" }
        }
    }

    fun selectModel(model: String) {
        modelMenuOpen = false
        scope.launch {
            runCatching {
                chatClient.applySettings(
                    RuntimeSettingsRequest(modelName = model.substringBefore('@'), modelVersion = model.substringAfter('@', "")),
                )
                refreshHealth()
            }
        }
    }

    fun cancelLoad() {
        scope.launch {
            runCatching { chatClient.cancelModelLoad() }
            refreshHealth()
        }
    }
}
