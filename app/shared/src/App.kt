package org.gsio.kkt

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.isMetaPressed
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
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
    KInferTheme { ChatContent(state, chatClient) }
}

// One Compose tree: screen layout, list and side panel share the same state.
@Suppress("LongMethod")
@Composable
private fun ChatContent(
    state: ChatState,
    chatClient: ChatClient,
) {
    val scope = rememberCoroutineScope()
    val listState = rememberLazyListState()
    BoxWithConstraints(
        modifier =
            Modifier
                .fillMaxSize()
                .background(chatColors.atmosphere),
    ) {
        val compactHeader = maxWidth < 520.dp
        val wide = maxWidth >= 780.dp
        val panelWidth = if (maxWidth >= 1000.dp) 320.dp else 284.dp
        val visible = remember(wide) { mutableStateOf(wide) }
        Column(modifier = Modifier.fillMaxSize()) {
            TopBar(
                compact = compactHeader,
                parameterLabel =
                    when {
                        !state.validParameters -> "Parameters !"
                        state.fields.parameters != null -> "Parameters •"
                        else -> "Parameters"
                    },
                onParameters = { visible.value = !visible.value },
                statusNote = state.statusNote,
                sending = state.sending,
                onSettings = { state.showSettings = true },
                onNewChat = state::newChat,
            )

            Box(Modifier.fillMaxSize()) {
                Column(Modifier.fillMaxSize().padding(end = if (wide && visible.value) panelWidth else 0.dp)) {
                    StatusStrip(state)

                    Box(
                        modifier =
                            Modifier
                                .weight(1f)
                                .fillMaxWidth(),
                    ) {
                        if (state.messages.isEmpty()) {
                            EmptyChatHint(
                                mode = state.health?.mode,
                                modifier = Modifier.align(Alignment.Center),
                            )
                        } else {
                            LazyColumn(
                                state = listState,
                                modifier = Modifier.fillMaxSize(),
                                contentPadding = PaddingValues(horizontal = 20.dp, vertical = 16.dp),
                                verticalArrangement = Arrangement.spacedBy(14.dp),
                            ) {
                                items(state.messages) { message ->
                                    MessageBubble(message)
                                }
                            }
                        }
                    }

                    ComposerBar(
                        draft = state.draft,
                        onDraftChange = { state.draft = it },
                        sending = state.sending,
                        modelLoading = state.liveLoad?.state == "loading",
                        onSend = state::send,
                        onStop = state::stop,
                        validParameters = state.validParameters,
                    )
                }
                androidx.compose.animation.AnimatedVisibility(
                    visible = visible.value,
                    modifier = Modifier.align(Alignment.CenterEnd),
                    enter = slideInHorizontally { it },
                    exit = slideOutHorizontally { it },
                ) {
                    RequestPanel(state, onClose = { visible.value = false }, modifier = Modifier.width(panelWidth))
                }
            }
        }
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
                state.health = null
                scope.launch { state.refreshHealth() }
            },
        )
    }
}

// Compose screens pass state and callbacks explicitly by convention.
@Suppress("LongParameterList")
@Composable
private fun TopBar(
    compact: Boolean,
    parameterLabel: String,
    onParameters: () -> Unit,
    statusNote: String,
    sending: Boolean,
    onSettings: () -> Unit,
    onNewChat: () -> Unit,
) {
    Column(
        modifier =
            Modifier
                .fillMaxWidth()
                .padding(if (compact) 12.dp else 20.dp, if (compact) 8.dp else 16.dp),
    ) {
        val actions: @Composable () -> Unit = {
            GhostButton(onClick = onParameters, label = parameterLabel, compact = compact)
            ThemeMenu(compact)
            GhostButton(onClick = onSettings, label = "Settings", compact = compact)
            GhostButton(onClick = onNewChat, label = "New chat", enabled = !sending, compact = compact)
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "k-infer",
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    style = MaterialTheme.typography.headlineSmall,
                    color = chatColors.text,
                )
                Text(
                    text = statusNote,
                    style = MaterialTheme.typography.bodySmall,
                    color = chatColors.subtleText,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(top = 2.dp),
                )
            }
            if (!compact) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { actions() }
            }
        }
        if (compact) {
            Row(
                modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) { actions() }
        }
        Spacer(Modifier.height(if (compact) 6.dp else 12.dp))
        HorizontalDivider(color = chatColors.border.copy(alpha = 0.55f))
    }
}

@Composable
private fun ThemeMenu(compact: Boolean) {
    val state = LocalThemeState.current
    val expanded = remember { mutableStateOf(false) }
    Box {
        GhostButton(onClick = { expanded.value = true }, label = "Theme", compact = compact)
        DropdownMenu(
            expanded = expanded.value,
            onDismissRequest = { expanded.value = false },
            containerColor = chatColors.panel,
        ) {
            palettes.forEach { palette ->
                DropdownMenuItem(
                    text = { Text(palette.name) },
                    leadingIcon = {
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            for (color in listOf(palette.blue, palette.cyan, palette.orange)) {
                                Spacer(Modifier.size(10.dp).background(color, CircleShape))
                            }
                        }
                    },
                    trailingIcon = { if (state.palette == palette) Text("✓", color = chatColors.accent) },
                    onClick = {
                        expanded.value = false
                        state.select(palette)
                    },
                )
            }
        }
    }
}

@Composable
private fun GhostButton(
    onClick: () -> Unit,
    label: String,
    enabled: Boolean = true,
    compact: Boolean,
) {
    OutlinedButton(
        onClick = onClick,
        enabled = enabled,
        shape = MaterialTheme.shapes.small,
        colors =
            ButtonDefaults.outlinedButtonColors(
                contentColor = chatColors.secondaryText,
                disabledContentColor = chatColors.subtleText.copy(alpha = 0.4f),
            ),
        contentPadding = PaddingValues(horizontal = if (compact) 5.dp else 10.dp, vertical = 8.dp),
    ) {
        Text(
            label,
            style = if (compact) MaterialTheme.typography.bodySmall else MaterialTheme.typography.titleSmall,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun EmptyChatHint(
    mode: String?,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier =
            modifier
                .padding(32.dp)
                .widthIn(max = 420.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(
            text = "Start a conversation",
            style = MaterialTheme.typography.displayLarge,
            color = chatColors.text.copy(alpha = 0.92f),
        )
        Text(
            text = "Local Metal when you have it. Cloud when you don’t. Type below to start.",
            style = MaterialTheme.typography.bodyMedium,
            color = chatColors.subtleText,
        )
        AnimatedVisibility(visible = !mode.isNullOrBlank(), enter = fadeIn(), exit = fadeOut()) {
            Text(
                text = mode.orEmpty(),
                style = MaterialTheme.typography.labelMedium,
                color = chatColors.accent,
                modifier = Modifier.padding(top = 4.dp),
            )
        }
    }
}

// One Compose tree: chips and the model picker lay out together.
@Suppress("LongMethod")
@Composable
private fun StatusStrip(state: ChatState) {
    val health = state.health
    val liveLoad = state.liveLoad
    val metrics = state.lastMetrics
    Column(
        modifier =
            Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        BoxWithConstraints(Modifier.fillMaxWidth()) {
            val compact = maxWidth < 500.dp
            val chips: @Composable () -> Unit = {
                StatusChip(
                    label = "Mode: ${health?.mode?.substringBefore(" (") ?: "offline"}",
                    accent = if (health == null) chatColors.danger else chatColors.live,
                )
                if (health != null) {
                    StatusChip(label = keyStatus(health), accent = chatColors.subtleText)
                }
            }
            val picker: @Composable () -> Unit = {
                val models = (health?.availableModels.orEmpty() + state.listedModels.map { it.id }).distinct()
                if (health != null) {
                    Box {
                        OutlinedButton(
                            modifier = if (compact) Modifier.fillMaxWidth() else Modifier,
                            onClick = state::openModelMenu,
                            enabled = liveLoad?.state != "loading",
                            shape = MaterialTheme.shapes.small,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                            colors =
                                ButtonDefaults.outlinedButtonColors(
                                    contentColor = chatColors.text,
                                ),
                        ) {
                            Text(
                                text = "Model: ${health.selectedModel ?: "—"}",
                                style = MaterialTheme.typography.labelLarge,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        DropdownMenu(
                            expanded = state.modelMenuOpen,
                            onDismissRequest = { state.modelMenuOpen = false },
                        ) {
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
            }

            if (compact) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        chips()
                    }
                    picker()
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    chips()
                    Spacer(Modifier.weight(1f))
                    picker()
                }
            }
        }

        AnimatedVisibility(
            visible = liveLoad?.state == "loading",
            enter = fadeIn() + slideInVertically(),
            exit = fadeOut(),
        ) {
            ModelLoadInlineProgress(progress = liveLoad, onCancel = state::cancelLoad)
        }

        if (liveLoad?.state != "loading" && metrics != null) {
            Text(
                text = metricsStatus(metrics),
                style = MaterialTheme.typography.labelMedium,
                color = chatColors.live,
            )
        }
    }
}

@Composable
private fun StatusChip(
    label: String,
    accent: Color,
) {
    val shape = RoundedCornerShape(8.dp)
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        modifier =
            Modifier
                .clip(shape)
                .background(chatColors.panel.copy(alpha = 0.9f))
                .border(1.dp, chatColors.border.copy(alpha = 0.7f), shape)
                .padding(horizontal = 10.dp, vertical = 5.dp),
    ) {
        Box(
            modifier =
                Modifier
                    .size(6.dp)
                    .clip(CircleShape)
                    .background(accent),
        )
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            color = chatColors.secondaryText,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

// One Compose tree: bubble chrome and its content cannot be laid out apart.
@Suppress("LongMethod")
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
                    .widthIn(max = 640.dp)
                    .clip(
                        RoundedCornerShape(
                            topStart = 16.dp,
                            topEnd = 16.dp,
                            bottomStart = if (mine) 16.dp else 4.dp,
                            bottomEnd = if (mine) 4.dp else 16.dp,
                        ),
                    ).background(if (mine) chatColors.userBubble else chatColors.assistantBubble)
                    .border(
                        width = 1.dp,
                        color =
                            if (mine) {
                                chatColors.liveMuted.copy(alpha = 0.35f)
                            } else {
                                chatColors.border.copy(alpha = 0.65f)
                            },
                        shape =
                            RoundedCornerShape(
                                topStart = 16.dp,
                                topEnd = 16.dp,
                                bottomStart = if (mine) 16.dp else 4.dp,
                                bottomEnd = if (mine) 4.dp else 16.dp,
                            ),
                    ).padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                text = if (mine) "you" else message.modelName ?: "assistant",
                style = MaterialTheme.typography.labelSmall,
                color = if (mine) chatColors.live else chatColors.accentMuted,
                fontWeight = FontWeight.Medium,
            )
            SelectionContainer {
                Text(
                    text = message.text.ifBlank { if (message.streaming) "…" else "" },
                    style = MaterialTheme.typography.bodyLarge,
                    color = chatColors.text,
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
                    color = chatColors.liveMuted,
                )
            }
        }
    }
}

// One Compose tree; the parameters are the composer's own state and callbacks.
@Suppress("LongMethod", "LongParameterList")
@Composable
private fun ComposerBar(
    draft: String,
    onDraftChange: (String) -> Unit,
    sending: Boolean,
    modelLoading: Boolean,
    onSend: () -> Unit,
    onStop: () -> Unit,
    validParameters: Boolean,
) {
    val canSend = validParameters && draft.isNotBlank() && !sending && !modelLoading
    Column(
        modifier =
            Modifier
                .fillMaxWidth()
                .background(chatColors.surface.copy(alpha = 0.92f))
                .padding(horizontal = 20.dp, vertical = 14.dp),
    ) {
        HorizontalDivider(
            color = chatColors.border.copy(alpha = 0.55f),
            modifier = Modifier.padding(bottom = 12.dp),
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            OutlinedTextField(
                value = draft,
                onValueChange = onDraftChange,
                modifier =
                    Modifier
                        .weight(1f)
                        .testTag("chat-composer")
                        .heightIn(min = 52.dp)
                        .onPreviewKeyEvent { event ->
                            if (event.key == Key.Enter && event.isMetaPressed && event.type == KeyEventType.KeyDown) {
                                if (canSend) onSend()
                                true
                            } else {
                                false
                            }
                        },
                placeholder = {
                    Text(
                        if (modelLoading) "Waiting for model…" else "Message",
                        color = chatColors.subtleText,
                    )
                },
                singleLine = true,
                enabled = !sending && !modelLoading,
                shape = MaterialTheme.shapes.medium,
                colors =
                    OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = chatColors.accent.copy(alpha = 0.7f),
                        unfocusedBorderColor = chatColors.border,
                        disabledBorderColor = chatColors.border.copy(alpha = 0.4f),
                        focusedContainerColor = chatColors.panel,
                        unfocusedContainerColor = chatColors.panel,
                        disabledContainerColor = chatColors.panel.copy(alpha = 0.6f),
                        focusedTextColor = chatColors.text,
                        unfocusedTextColor = chatColors.text,
                        cursorColor = chatColors.cursor,
                    ),
            )
            if (sending) {
                Button(
                    onClick = onStop,
                    shape = MaterialTheme.shapes.medium,
                    colors =
                        ButtonDefaults.buttonColors(
                            containerColor = chatColors.danger,
                            contentColor = MaterialTheme.colorScheme.onError,
                        ),
                    contentPadding = PaddingValues(horizontal = 18.dp, vertical = 14.dp),
                ) {
                    Text("Stop", style = MaterialTheme.typography.titleSmall)
                }
            } else {
                Button(
                    onClick = onSend,
                    enabled = canSend,
                    shape = MaterialTheme.shapes.medium,
                    colors =
                        ButtonDefaults.buttonColors(
                            containerColor = chatColors.accent,
                            contentColor = MaterialTheme.colorScheme.onPrimary,
                            disabledContainerColor = chatColors.accentMuted.copy(alpha = 0.35f),
                            disabledContentColor = chatColors.subtleText,
                        ),
                    contentPadding = PaddingValues(horizontal = 18.dp, vertical = 14.dp),
                ) {
                    Text("Send", style = MaterialTheme.typography.titleSmall)
                }
            }
        }
    }
}
