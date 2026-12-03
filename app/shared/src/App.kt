package org.gsio.kkt

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import org.jetbrains.compose.reload.DevelopmentEntryPoint
import kotlin.math.round

@Composable
@Preview
@DevelopmentEntryPoint
fun App(chatClient: ChatClient = remember { ChatClient() }) {
    MaterialTheme {
        var messages by remember { mutableStateOf(listOf<ChatMessage>()) }
        var draft by remember { mutableStateOf("") }
        var sending by remember { mutableStateOf(false) }
        var sessionId by remember { mutableStateOf(newSessionId()) }
        var health by remember { mutableStateOf<ServerHealthResponse?>(null) }
        var liveLoad by remember { mutableStateOf<ModelLoadProgress?>(null) }
        var lastMetrics by remember { mutableStateOf<GenerationMetrics?>(null) }
        var statusNote by remember { mutableStateOf("Connecting…") }
        var showSettings by remember { mutableStateOf(false) }
        var modelMenuOpen by remember { mutableStateOf(false) }
        var streamJob by remember { mutableStateOf<Job?>(null) }
        var loadStreamEpoch by remember { mutableStateOf(0) }
        val scope = rememberCoroutineScope()
        val listState = rememberLazyListState()

        suspend fun refreshHealth() {
            try {
                val wasLoading = liveLoad?.state == "loading"
                val h = chatClient.health()
                health = h
                lastMetrics = h.lastMetrics ?: lastMetrics
                val load = h.modelLoad
                liveLoad = load
                statusNote =
                    when (load?.state) {
                        "loading" -> {
                            load.message ?: "Loading model…"
                        }

                        "failed", "cancelled" -> {
                            listOfNotNull(load.message, load.error).joinToString(" — ")
                        }

                        "ready" -> {
                            buildString {
                                append(h.setupHints.firstOrNull() ?: "Backend: ${h.mode}")
                                (h.lastModelLoadMs ?: load.lastLoadMs)?.let { append(" · last load ${it}ms") }
                            }
                        }

                        else -> {
                            h.setupHints.firstOrNull() ?: "Backend: ${h.mode}"
                        }
                    }
                if (load?.state == "loading" && !wasLoading) {
                    loadStreamEpoch += 1
                }
            } catch (error: Exception) {
                val (msg, hint) = ConnectionHints.forThrowable(error, chatClient.baseUrl)
                health = null
                statusNote = "$msg — $hint"
            }
        }

        LaunchedEffect(Unit) {
            refreshHealth()
        }

        // Push model-load progress instead of polling /health.
        LaunchedEffect(loadStreamEpoch) {
            if (liveLoad?.state != "loading" && health?.modelLoad?.state != "loading") return@LaunchedEffect
            chatClient.modelLoadStream().collect { update ->
                liveLoad = update
                health = health?.copy(modelLoad = update)
                statusNote = update.message ?: statusNote
                if (update.state != "loading") {
                    refreshHealth()
                }
            }
        }

        fun newChat() {
            streamJob?.cancel()
            streamJob = null
            scope.launch {
                runCatching { chatClient.clearSession(sessionId) }
                sessionId = newSessionId()
                messages = emptyList()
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
            if (text.isEmpty() || sending) return
            draft = ""
            messages = messages + ChatMessage(ChatRole.User, text) +
                ChatMessage(ChatRole.Assistant, "", streaming = true)
            sending = true
            streamJob?.cancel()
            streamJob =
                scope.launch {
                    var assembled = ""
                    var hint: String? = null
                    try {
                        chatClient.stream(sessionId, text).collect { event ->
                            when (event.type) {
                                "status" -> {
                                    statusNote = "Backend: ${event.mode ?: health?.mode ?: "…"}"
                                }

                                "token" -> {
                                    assembled += event.text.orEmpty()
                                    messages = messages.dropLast(1) +
                                        ChatMessage(
                                            role = ChatRole.Assistant,
                                            text = assembled,
                                            streaming = true,
                                        )
                                }

                                "metrics" -> {
                                    lastMetrics = event.metrics
                                    messages = messages.dropLast(1) +
                                        ChatMessage(
                                            role = ChatRole.Assistant,
                                            text = assembled,
                                            streaming = true,
                                            metrics = event.metrics,
                                        )
                                }

                                "error" -> {
                                    assembled = event.message ?: assembled.ifBlank { "Request failed" }
                                    hint = event.hint
                                    messages = messages.dropLast(1) +
                                        ChatMessage(
                                            role = ChatRole.Assistant,
                                            text = assembled,
                                            streaming = false,
                                            errorHint = hint,
                                        )
                                }

                                "done" -> {
                                    messages = messages.dropLast(1) +
                                        ChatMessage(
                                            role = ChatRole.Assistant,
                                            text = assembled.ifBlank { "(empty reply)" },
                                            streaming = false,
                                            metrics = lastMetrics,
                                            errorHint = hint,
                                        )
                                }
                            }
                        }
                    } finally {
                        sending = false
                        streamJob = null
                        refreshHealth()
                    }
                }
        }

        Column(
            modifier =
                Modifier
                    .background(MaterialTheme.colorScheme.background)
                    .fillMaxSize()
                    .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("k-infer", style = MaterialTheme.typography.headlineSmall)
                    Text(
                        text = statusNote,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { showSettings = true }) { Text("Settings") }
                    OutlinedButton(onClick = ::newChat, enabled = !sending) { Text("New chat") }
                }
            }

            StatusStrip(
                health = health,
                liveLoad = liveLoad,
                metrics = lastMetrics,
                modelMenuOpen = modelMenuOpen,
                onModelMenuChange = { modelMenuOpen = it },
                onSelectModel = { model ->
                    modelMenuOpen = false
                    scope.launch {
                        runCatching {
                            chatClient.applySettings(RuntimeSettingsRequest(modelName = model))
                            refreshHealth()
                        }
                    }
                },
                onCancelLoad = {
                    scope.launch {
                        runCatching { chatClient.cancelModelLoad() }
                        refreshHealth()
                    }
                },
                sendBlocked = liveLoad?.state == "loading",
            )

            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f).fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(messages) { message ->
                    MessageBubble(message)
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                val modelLoading = liveLoad?.state == "loading"
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it },
                    modifier = Modifier.weight(1f),
                    placeholder = {
                        Text(if (modelLoading) "Waiting for model…" else "Message")
                    },
                    singleLine = true,
                    enabled = !sending && !modelLoading,
                )
                if (sending) {
                    Button(onClick = ::stop) { Text("Stop") }
                } else {
                    Button(
                        onClick = ::send,
                        enabled = draft.isNotBlank() && !modelLoading,
                    ) { Text("Send") }
                }
            }
        }

        LaunchedEffect(messages.size, messages.lastOrNull()?.text) {
            if (messages.isNotEmpty()) listState.animateScrollToItem(messages.lastIndex)
        }

        if (showSettings) {
            SettingsDialog(
                chatClient = chatClient,
                health = health,
                onDismiss = { showSettings = false },
                onSaved = {
                    showSettings = false
                    scope.launch { refreshHealth() }
                },
            )
        }
    }
}

@Composable
private fun StatusStrip(
    health: ServerHealthResponse?,
    liveLoad: ModelLoadProgress?,
    metrics: GenerationMetrics?,
    modelMenuOpen: Boolean,
    onModelMenuChange: (Boolean) -> Unit,
    onSelectModel: (String) -> Unit,
    onCancelLoad: () -> Unit,
    sendBlocked: Boolean = false,
) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Mode: ${health?.mode ?: "offline"}",
                style = MaterialTheme.typography.labelLarge,
            )
            if (health != null) {
                Text(
                    text =
                        buildString {
                            append("keys: ")
                            append(if (health.hasOpenAiKey) "openai " else "")
                            append(if (health.hasGroqKey) "groq" else "")
                            if (!health.hasOpenAiKey && !health.hasGroqKey) append("none")
                        }.trim(),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            val models = health?.availableModels.orEmpty()
            if (models.isNotEmpty()) {
                OutlinedButton(
                    onClick = { onModelMenuChange(true) },
                    enabled = !sendBlocked,
                ) {
                    Text("Model: ${health?.selectedModel ?: "—"}")
                }
                DropdownMenu(expanded = modelMenuOpen, onDismissRequest = { onModelMenuChange(false) }) {
                    models.forEach { model ->
                        DropdownMenuItem(
                            text = { Text(model) },
                            onClick = { onSelectModel(model) },
                        )
                    }
                }
            }
        }
        if (liveLoad?.state == "loading") {
            ModelLoadInlineProgress(progress = liveLoad, onCancel = onCancelLoad)
        } else if (metrics != null) {
            Text(
                text =
                    buildString {
                        metrics.ttftMs?.let { append("TTFT ${it.toInt()}ms  ") }
                        metrics.outputTokensPerSec?.let { append("${formatRate(it)} tok/s  ") }
                        metrics.generatedTokens?.let { append("$it gen  ") }
                        metrics.totalMs?.let { append("total ${it.toInt()}ms") }
                    }.trim(),
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.primary,
            )
        }
    }
}

@Composable
private fun MessageBubble(message: ChatMessage) {
    val mine = message.role == ChatRole.User
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (mine) Arrangement.End else Arrangement.Start,
    ) {
        Column(
            modifier =
                Modifier
                    .background(
                        color =
                            if (mine) {
                                MaterialTheme.colorScheme.primaryContainer
                            } else {
                                MaterialTheme.colorScheme.secondaryContainer
                            },
                        shape = RoundedCornerShape(12.dp),
                    ).padding(horizontal = 12.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            SelectionContainer {
                Text(
                    text = message.text.ifBlank { if (message.streaming) "…" else "" },
                    color =
                        if (mine) {
                            MaterialTheme.colorScheme.onPrimaryContainer
                        } else {
                            MaterialTheme.colorScheme.onSecondaryContainer
                        },
                )
            }
            message.errorHint?.let {
                Text(
                    text = it,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
            message.metrics?.outputTokensPerSec?.let {
                Text(
                    text = "${formatRate(it)} tok/s",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = 0.7f),
                )
            }
        }
    }
}

@Composable
private fun SettingsDialog(
    chatClient: ChatClient,
    health: ServerHealthResponse?,
    onDismiss: () -> Unit,
    onSaved: () -> Unit,
) {
    var baseUrl by remember { mutableStateOf(chatClient.baseUrl) }
    var openAiKey by remember { mutableStateOf("") }
    var groqKey by remember { mutableStateOf("") }
    var backend by remember { mutableStateOf(health?.preferredBackend ?: "auto") }
    var modelRepo by remember { mutableStateOf(health?.modelRepositoryPath.orEmpty()) }
    var modelName by remember { mutableStateOf(health?.selectedModel.orEmpty()) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Settings") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    value = baseUrl,
                    onValueChange = { baseUrl = it },
                    label = { Text("Server URL") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                OutlinedTextField(
                    value = modelRepo,
                    onValueChange = { modelRepo = it },
                    label = { Text("Model repository path") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                OutlinedTextField(
                    value = modelName,
                    onValueChange = { modelName = it },
                    label = { Text("Model name (subdir under repository)") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                OutlinedTextField(
                    value = backend,
                    onValueChange = { backend = it },
                    label = { Text("Backend (auto|triton-metal|openai|groq|echo)") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                OutlinedTextField(
                    value = openAiKey,
                    onValueChange = { openAiKey = it },
                    label = { Text("OpenAI API key") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                OutlinedTextField(
                    value = groqKey,
                    onValueChange = { groqKey = it },
                    label = { Text("Groq API key") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                Text(
                    text =
                        "Repository is a Triton model repo (e.g. ./models or a folder of Qwen/Llama dirs). " +
                            "Keys stay in the running server only.",
                    style = MaterialTheme.typography.bodySmall,
                )
                error?.let {
                    Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                }
            }
        },
        confirmButton = {
            TextButton(
                enabled = !busy,
                onClick = {
                    busy = true
                    error = null
                    scope.launch {
                        try {
                            chatClient.updateBaseUrl(baseUrl)
                            chatClient.applySettings(
                                RuntimeSettingsRequest(
                                    openAiApiKey = openAiKey.takeIf { it.isNotBlank() },
                                    groqApiKey = groqKey.takeIf { it.isNotBlank() },
                                    preferredBackend = backend,
                                    modelRepositoryPath = modelRepo.takeIf { it.isNotBlank() },
                                    modelName = modelName.takeIf { it.isNotBlank() },
                                ),
                            )
                            onSaved()
                        } catch (e: Exception) {
                            val (msg, hint) = ConnectionHints.forThrowable(e, chatClient.baseUrl)
                            error = "$msg — $hint"
                            busy = false
                        }
                    }
                },
            ) { Text("Save") }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        },
    )
}

private fun newSessionId(): String {
    val alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    return buildString {
        append("session-")
        repeat(8) { append(alphabet.random()) }
    }
}

private fun formatRate(value: Double): String {
    val tenths = round(value * 10.0) / 10.0
    return tenths.toString()
}
