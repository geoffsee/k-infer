package org.gsio.kkt

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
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

// One Compose tree with a branch per load state; the states share the layout.
// Indeterminate sweep duration for the progress bar, in milliseconds.
private const val PROGRESS_SWEEP_MS = 1400

// Percentages arrive as 0..100; Compose progress takes a 0f..1f fraction.
private const val PERCENT_MAX = 100

// How many recent pipeline stages the inline progress list keeps visible.
private const val VISIBLE_STAGES = 4

@Suppress("LongMethod", "CyclomaticComplexMethod")
@Composable
fun ModelLoadGateScreen(
    title: String,
    progress: ModelLoadProgress?,
    waitingServer: Boolean,
    error: String?,
    actions: GateActions = GateActions(),
) {
    val (onCancel, onRetry, onContinueAnyway) = actions
    KInferTheme {
        val pulse = rememberInfiniteTransition(label = "boot-pulse")
        val pulseScale by pulse.animateFloat(
            initialValue = 0.92f,
            targetValue = 1.08f,
            animationSpec =
                infiniteRepeatable(
                    animation = tween(PROGRESS_SWEEP_MS, easing = LinearEasing),
                    repeatMode = RepeatMode.Reverse,
                ),
            label = "boot-pulse-scale",
        )

        Box(
            modifier =
                Modifier
                    .fillMaxSize()
                    .background(chatColors.atmosphere),
            contentAlignment = Alignment.Center,
        ) {
            Column(
                modifier =
                    Modifier
                        .widthIn(max = 480.dp)
                        .fillMaxWidth()
                        .padding(28.dp),
                verticalArrangement = Arrangement.spacedBy(18.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Box(
                    modifier =
                        Modifier
                            .size(14.dp)
                            .scale(if (error == null || waitingServer) pulseScale else 1f)
                            .clip(CircleShape)
                            .background(
                                when {
                                    error != null && !waitingServer -> chatColors.danger
                                    else -> chatColors.accent
                                },
                            ),
                )

                Text(
                    text = title,
                    style = MaterialTheme.typography.displayLarge,
                    color = chatColors.text,
                )

                Text(
                    text =
                        when {
                            waitingServer && progress == null -> "Connecting to chat server…"
                            else -> progress?.message ?: "Loading model…"
                        },
                    style = MaterialTheme.typography.bodyLarge,
                    color = chatColors.secondaryText,
                )

                val pct = progress?.percent
                if (progress?.state == "loading" && pct != null) {
                    LinearProgressIndicator(
                        progress = { pct.coerceIn(0, PERCENT_MAX) / PERCENT_MAX.toFloat() },
                        modifier =
                            Modifier
                                .fillMaxWidth()
                                .height(4.dp)
                                .clip(RoundedCornerShape(2.dp)),
                        color = chatColors.accent,
                        trackColor = chatColors.border,
                    )
                } else if (progress?.state == "loading" || waitingServer) {
                    LinearProgressIndicator(
                        modifier =
                            Modifier
                                .fillMaxWidth()
                                .height(4.dp)
                                .clip(RoundedCornerShape(2.dp)),
                        color = chatColors.accent,
                        trackColor = chatColors.border,
                    )
                }

                val meta = buildLoadMeta(progress)
                if (meta.isNotBlank()) {
                    Text(
                        text = meta,
                        style = MaterialTheme.typography.labelMedium,
                        color = chatColors.live,
                    )
                }

                val stages = progress?.stages.orEmpty()
                if (stages.isNotEmpty()) {
                    Column(
                        modifier =
                            Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .background(chatColors.panel.copy(alpha = 0.85f))
                                .border(1.dp, chatColors.border.copy(alpha = 0.65f), RoundedCornerShape(12.dp))
                                .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        stages.forEach { stage ->
                            val marker = stageMarker(stage.state)
                            val duration = stage.durationMs?.let { " (${it}ms)" }.orEmpty()
                            Text(
                                text = "$marker ${stage.label}$duration",
                                style = MaterialTheme.typography.labelSmall,
                                color =
                                    when (stage.state) {
                                        "active" -> chatColors.accent
                                        "failed" -> chatColors.danger
                                        "done" -> chatColors.liveMuted
                                        else -> chatColors.subtleText
                                    },
                            )
                        }
                    }
                }

                error?.let {
                    Text(
                        text = it,
                        color = chatColors.danger,
                        style = MaterialTheme.typography.bodySmall,
                    )
                }

                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (onCancel != null) {
                        OutlinedButton(onClick = onCancel) { Text("Cancel load") }
                    }
                    if (onRetry != null) {
                        Button(
                            onClick = onRetry,
                            colors =
                                ButtonDefaults.buttonColors(
                                    containerColor = chatColors.accent,
                                    contentColor = MaterialTheme.colorScheme.onPrimary,
                                ),
                        ) { Text("Retry") }
                    }
                    if (onContinueAnyway != null) {
                        OutlinedButton(onClick = onContinueAnyway) { Text("Continue anyway") }
                    }
                }
            }
        }
    }
}

// One Compose tree: progress bar, label and cancel share one box.
@Suppress("LongMethod")
@Composable
fun ModelLoadInlineProgress(
    progress: ModelLoadProgress?,
    onCancel: (() -> Unit)? = null,
) {
    if (progress?.state != "loading") return
    Column(
        modifier =
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(12.dp))
                .background(chatColors.panel.copy(alpha = 0.9f))
                .border(1.dp, chatColors.border.copy(alpha = 0.65f), RoundedCornerShape(12.dp))
                .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val pct = progress.percent
        if (pct != null) {
            LinearProgressIndicator(
                progress = { pct.coerceIn(0, PERCENT_MAX) / PERCENT_MAX.toFloat() },
                modifier =
                    Modifier
                        .fillMaxWidth()
                        .height(3.dp)
                        .clip(RoundedCornerShape(2.dp)),
                color = chatColors.accent,
                trackColor = chatColors.border,
            )
        } else {
            LinearProgressIndicator(
                modifier =
                    Modifier
                        .fillMaxWidth()
                        .height(3.dp)
                        .clip(RoundedCornerShape(2.dp)),
                color = chatColors.accent,
                trackColor = chatColors.border,
            )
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
                color = chatColors.accent,
                modifier = Modifier.weight(1f),
            )
            if (onCancel != null) {
                OutlinedButton(onClick = onCancel) { Text("Cancel") }
            }
        }
        progress.stages.filter { it.state == "active" || it.state == "done" }.takeLast(VISIBLE_STAGES).forEach { stage ->
            val marker = if (stage.state == "done") "✓" else "→"
            Text(
                text = "$marker ${stage.label}",
                style = MaterialTheme.typography.labelSmall,
                color = chatColors.subtleText,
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
