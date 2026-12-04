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
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch
import org.jetbrains.compose.reload.DevelopmentEntryPoint

@Composable
@Preview
@DevelopmentEntryPoint
fun App(chatClient: ChatClient = remember { ChatClient() }) {
    val scope = rememberCoroutineScope()
    val state = remember(chatClient) { ChatState(chatClient, scope) }
    LaunchedEffect(state) { state.refreshHealth() }
    LaunchedEffect(state.loadStreamEpoch) { state.watchModelLoad() }
    MaterialTheme { ChatContent(state, chatClient) }
}

@Composable
private fun ChatContent(
    state: ChatState,
    chatClient: ChatClient,
) {
    val scope = rememberCoroutineScope()
    val listState = rememberLazyListState()
    Column(
        modifier =
            Modifier
                .background(MaterialTheme.colorScheme.background)
                .fillMaxSize()
                .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ChatHeader(state)

        StatusStrip(state)

        LazyColumn(
            state = listState,
            modifier = Modifier.weight(1f).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            items(state.messages) { message ->
                MessageBubble(message)
            }
        }

        ChatInput(state)
    }

    LaunchedEffect(state.messages.size, state.messages.lastOrNull()?.text) {
        if (state.messages.isNotEmpty()) listState.animateScrollToItem(state.messages.lastIndex)
    }

    if (state.showSettings) {
        SettingsDialog(
            chatClient = chatClient,
            health = state.health,
            onDismiss = { state.showSettings = false },
            onSaved = {
                state.showSettings = false
                scope.launch { state.refreshHealth() }
            },
        )
    }
}

@Composable
private fun ChatHeader(state: ChatState) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text("k-infer", style = MaterialTheme.typography.headlineSmall)
            Text(
                text = state.statusNote,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { state.showSettings = true }) { Text("Settings") }
            OutlinedButton(onClick = state::newChat, enabled = !state.sending) { Text("New chat") }
        }
    }
}

@Composable
private fun ChatInput(state: ChatState) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        val modelLoading = state.liveLoad?.state == "loading"
        OutlinedTextField(
            value = state.draft,
            onValueChange = { state.draft = it },
            modifier = Modifier.weight(1f),
            placeholder = {
                Text(if (modelLoading) "Waiting for model…" else "Message")
            },
            singleLine = true,
            enabled = !state.sending && !modelLoading,
        )
        if (state.sending) {
            Button(onClick = state::stop) { Text("Stop") }
        } else {
            Button(
                onClick = state::send,
                enabled = state.draft.isNotBlank() && !modelLoading,
            ) { Text("Send") }
        }
    }
}

@Composable
private fun StatusStrip(state: ChatState) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Mode: ${state.health?.mode ?: "offline"}",
                style = MaterialTheme.typography.labelLarge,
            )
            if (state.health != null) {
                Text(
                    text =
                        keyStatus(state.health!!),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            val models = (state.health?.availableModels.orEmpty() + state.listedModels.map { it.id }).distinct()
            if (state.health != null) {
                OutlinedButton(
                    onClick = state::openModelMenu,
                    enabled = state.liveLoad?.state != "loading",
                ) {
                    Text("Model: ${state.health?.selectedModel ?: "—"}")
                }
                DropdownMenu(expanded = state.modelMenuOpen, onDismissRequest = { state.modelMenuOpen = false }) {
                    models.forEach { model ->
                        val snapshot = state.listedModels.any { it.id == model && it.capability == "snapshot" }
                        DropdownMenuItem(
                            enabled = !snapshot,
                            text = { Text(if (snapshot) "$model (snapshot only)" else model) },
                            onClick = { state.selectModel(model) },
                        )
                    }
                }
            }
        }
        if (state.liveLoad?.state == "loading") {
            ModelLoadInlineProgress(progress = state.liveLoad, onCancel = state::cancelLoad)
        } else if (state.lastMetrics != null) {
            Text(
                text =
                    metricsStatus(state.lastMetrics!!),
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
