package org.gsio.kkt

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch

/**
 * Waits until the server is reachable and its initial model load is complete.
 */
@Composable
fun ModelLoadGate(
    chatClient: ChatClient,
    onReady: @Composable () -> Unit,
    title: String = "k-infer",
    allowContinueOnFailure: Boolean = true,
) {
    val state = remember(chatClient) { ModelGateState(chatClient, allowContinueOnFailure) }
    val scope = rememberCoroutineScope()
    LaunchedEffect(state.generation) { state.load() }
    MaterialTheme {
        if (state.phase == GatePhase.Ready) {
            onReady()
        } else {
            ModelLoadGateScreen(
                title = title,
                progress = state.progress,
                waitingServer = state.phase == GatePhase.WaitingServer,
                error = state.error.takeIf { state.phase != GatePhase.LoadingModel },
                actions =
                    gateActions(state, allowContinueOnFailure) {
                        scope.launch { runCatching { chatClient.cancelModelLoad() } }
                    },
            )
        }
    }
}

internal fun gateActions(
    state: ModelGateState,
    allowContinueOnFailure: Boolean,
    cancel: () -> Unit,
): GateActions {
    val failed = state.phase == GatePhase.Failed
    val waitingWithError = state.phase == GatePhase.WaitingServer && state.error != null
    return GateActions(
        onCancel = cancel.takeIf { state.phase == GatePhase.LoadingModel },
        onRetry =
            if (failed || waitingWithError) {
                { state.generation += 1 }
            } else {
                null
            },
        onContinueAnyway =
            if (failed && allowContinueOnFailure) {
                { state.phase = GatePhase.Ready }
            } else {
                null
            },
    )
}

data class GateActions(
    val onCancel: (() -> Unit)? = null,
    val onRetry: (() -> Unit)? = null,
    val onContinueAnyway: (() -> Unit)? = null,
)

@Composable
fun ModelLoadGateScreen(
    title: String,
    progress: ModelLoadProgress?,
    waitingServer: Boolean,
    error: String?,
    actions: GateActions = GateActions(),
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(title, style = MaterialTheme.typography.headlineMedium)
        if (error == null || waitingServer) CircularProgressIndicator()
        GateDetails(progress, waitingServer)
        error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        GateButtons(actions)
    }
}

@Composable
private fun GateDetails(
    progress: ModelLoadProgress?,
    waitingServer: Boolean,
) {
    Column(
        modifier = Modifier.widthIn(max = 480.dp).fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (progress?.state == "loading") {
            LoadProgressBar(progress.percent)
        } else if (waitingServer) {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }
        Text(
            text = if (waitingServer && progress == null) "Connecting to chat server…" else progress?.message ?: "Loading model…",
            style = MaterialTheme.typography.bodyMedium,
        )
        val meta = buildLoadMeta(progress)
        if (meta.isNotBlank()) {
            Text(meta, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        GateStages(progress?.stages.orEmpty())
    }
}

@Composable
private fun LoadProgressBar(percent: Int?) {
    if (percent == null) {
        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
    } else {
        LinearProgressIndicator(
            progress = { percent.coerceIn(0, PERCENT_MAX) / PERCENT_MAX.toFloat() },
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@Composable
private fun GateStages(stages: List<ModelLoadStage>) {
    if (stages.isEmpty()) return
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        stages.forEach { stage ->
            val duration = stage.durationMs?.let { " (${it}ms)" }.orEmpty()
            Text(
                text = "${stageMarker(stage.state)} ${stage.label}$duration",
                style = MaterialTheme.typography.labelSmall,
                color =
                    when (stage.state) {
                        "active" -> MaterialTheme.colorScheme.primary
                        "failed" -> MaterialTheme.colorScheme.error
                        else -> MaterialTheme.colorScheme.onSurfaceVariant
                    },
            )
        }
    }
}

internal fun stageMarker(state: String): String =
    when (state) {
        "done" -> "✓"
        "active" -> "→"
        "failed" -> "✗"
        "skipped" -> "·"
        else -> "○"
    }

@Composable
private fun GateButtons(actions: GateActions) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        actions.onCancel?.let { OutlinedButton(onClick = it) { Text("Cancel load") } }
        actions.onRetry?.let { Button(onClick = it) { Text("Retry") } }
        actions.onContinueAnyway?.let { OutlinedButton(onClick = it) { Text("Continue anyway") } }
    }
}

@Composable
fun ModelLoadInlineProgress(
    progress: ModelLoadProgress?,
    onCancel: (() -> Unit)? = null,
) {
    if (progress?.state != "loading") return
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        val pct = progress.percent
        if (pct != null) {
            LinearProgressIndicator(
                progress = { pct.coerceIn(0, PERCENT_MAX) / PERCENT_MAX.toFloat() },
                modifier = Modifier.fillMaxWidth(),
            )
        } else {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text =
                    buildString {
                        append(progress.message ?: "Loading model…")
                        val meta = buildLoadMeta(progress)
                        if (meta.isNotBlank()) append("  ·  ").append(meta)
                    },
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.weight(1f),
            )
            if (onCancel != null) {
                TextButtonLike(onClick = onCancel, label = "Cancel")
            }
        }
        progress.stages.filter { it.state == "active" || it.state == "done" }.takeLast(INLINE_STAGE_COUNT).forEach { stage ->
            val marker = if (stage.state == "done") "✓" else "→"
            Text(
                text = "$marker ${stage.label}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun TextButtonLike(
    onClick: () -> Unit,
    label: String,
) {
    OutlinedButton(onClick = onClick) { Text(label) }
}

private const val PERCENT_MAX = 100
private const val INLINE_STAGE_COUNT = 4
