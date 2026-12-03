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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.round

/**
 * Full-screen gate that waits until the server is reachable and model load is not in progress.
 * Used by desktop boot (after process spawn) and web entry for parity.
 */
@Composable
fun ModelLoadGate(
    chatClient: ChatClient,
    onReady: @Composable () -> Unit,
    title: String = "k-infer",
    allowContinueOnFailure: Boolean = true,
) {
    MaterialTheme {
        ModelLoadGateContent(
            chatClient = chatClient,
            onReady = onReady,
            title = title,
            allowContinueOnFailure = allowContinueOnFailure,
        )
    }
}

@Composable
private fun ModelLoadGateContent(
    chatClient: ChatClient,
    onReady: @Composable () -> Unit,
    title: String,
    allowContinueOnFailure: Boolean,
) {
    var phase by remember { mutableStateOf(GatePhase.WaitingServer) }
    var progress by remember { mutableStateOf<ModelLoadProgress?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var generation by remember { mutableStateOf(0) }
    val scope = rememberCoroutineScope()

    LaunchedEffect(generation) {
        phase = GatePhase.WaitingServer
        progress = null
        error = null
        // Wait until /health answers.
        var health: ServerHealthResponse? = null
        var attempts = 0
        while (isActive && health == null && attempts < 180) {
            try {
                health = chatClient.health()
            } catch (t: Throwable) {
                error = ConnectionHints.forThrowable(t, chatClient.baseUrl).let { (m, h) -> "$m\n$h" }
                delay(500)
            }
            attempts++
        }
        val initial = health
        if (initial == null) {
            phase = GatePhase.Failed
            return@LaunchedEffect
        }
        error = null
        val load = initial.modelLoad
        if (load == null || load.state != "loading") {
            progress = load
            phase =
                if (load?.state == "failed" && !allowContinueOnFailure) {
                    GatePhase.Failed
                } else {
                    GatePhase.Ready
                }
            return@LaunchedEffect
        }

        phase = GatePhase.LoadingModel
        progress = load
        chatClient.modelLoadStream().collect { update ->
            progress = update
            if (update.state != "loading") {
                phase =
                    when {
                        update.state == "failed" && !allowContinueOnFailure -> GatePhase.Failed
                        update.state == "cancelled" && !allowContinueOnFailure -> GatePhase.Failed
                        else -> GatePhase.Ready
                    }
            }
        }
        if (phase == GatePhase.LoadingModel) {
            phase = GatePhase.Ready
        }
    }

    when (phase) {
        GatePhase.Ready -> {
            onReady()
        }

        GatePhase.WaitingServer, GatePhase.LoadingModel, GatePhase.Failed -> {
            ModelLoadGateScreen(
                title = title,
                progress = progress,
                waitingServer = phase == GatePhase.WaitingServer,
                error = error.takeIf { phase == GatePhase.Failed || phase == GatePhase.WaitingServer },
                onCancel =
                    if (phase == GatePhase.LoadingModel) {
                        {
                            scope.launch {
                                runCatching { chatClient.cancelModelLoad() }
                            }
                        }
                    } else {
                        null
                    },
                onRetry =
                    if (phase == GatePhase.Failed || (phase == GatePhase.WaitingServer && error != null)) {
                        { generation += 1 }
                    } else {
                        null
                    },
                onContinueAnyway =
                    if (phase == GatePhase.Failed && allowContinueOnFailure) {
                        { phase = GatePhase.Ready }
                    } else {
                        null
                    },
            )
        }
    }
}

private enum class GatePhase { WaitingServer, LoadingModel, Ready, Failed }

@Composable
fun ModelLoadGateScreen(
    title: String,
    progress: ModelLoadProgress?,
    waitingServer: Boolean,
    error: String?,
    onCancel: (() -> Unit)?,
    onRetry: (() -> Unit)?,
    onContinueAnyway: (() -> Unit)?,
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(title, style = MaterialTheme.typography.headlineMedium)
        if (error == null || waitingServer) {
            CircularProgressIndicator()
        }
        Column(
            modifier = Modifier.widthIn(max = 480.dp).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            val pct = progress?.percent
            if (progress?.state == "loading" && pct != null) {
                LinearProgressIndicator(
                    progress = { pct.coerceIn(0, 100) / 100f },
                    modifier = Modifier.fillMaxWidth(),
                )
            } else if (progress?.state == "loading" || waitingServer) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }

            Text(
                text =
                    when {
                        waitingServer && progress == null -> "Connecting to chat server…"
                        else -> progress?.message ?: "Loading model…"
                    },
                style = MaterialTheme.typography.bodyMedium,
            )

            val meta = buildLoadMeta(progress)
            if (meta.isNotBlank()) {
                Text(
                    text = meta,
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            val stages = progress?.stages.orEmpty()
            if (stages.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    stages.forEach { stage ->
                        val marker =
                            when (stage.state) {
                                "done" -> "✓"
                                "active" -> "→"
                                "failed" -> "✗"
                                "skipped" -> "·"
                                else -> "○"
                            }
                        val duration = stage.durationMs?.let { " (${it}ms)" }.orEmpty()
                        Text(
                            text = "$marker ${stage.label}$duration",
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
        }

        error?.let {
            Text(it, color = MaterialTheme.colorScheme.error)
        }

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (onCancel != null) {
                OutlinedButton(onClick = onCancel) { Text("Cancel load") }
            }
            if (onRetry != null) {
                Button(onClick = onRetry) { Text("Retry") }
            }
            if (onContinueAnyway != null) {
                OutlinedButton(onClick = onContinueAnyway) { Text("Continue anyway") }
            }
        }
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
                progress = { pct.coerceIn(0, 100) / 100f },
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
        progress.stages.filter { it.state == "active" || it.state == "done" }.takeLast(4).forEach { stage ->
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

internal fun buildLoadMeta(progress: ModelLoadProgress?): String {
    if (progress == null) return ""
    return buildString {
        progress.percent?.let { append("$it%") }
        val bytes = formatBytePair(progress.bytesLoaded, progress.totalBytes)
        if (bytes != null) {
            if (isNotEmpty()) append("  ")
            append(bytes)
        }
        progress.etaMs?.let { eta ->
            if (isNotEmpty()) append("  ")
            append("ETA ").append(formatEta(eta))
        }
        progress.lastLoadMs?.takeIf { progress.state == "ready" }?.let { ms ->
            if (isNotEmpty()) append("  ")
            append("last load ${ms}ms")
        }
    }
}

internal fun formatBytePair(
    loaded: Long?,
    total: Long?,
): String? {
    if (total == null || total <= 0L) return null
    val loadedLabel = formatBytes(loaded ?: 0L)
    return "$loadedLabel / ${formatBytes(total)}"
}

internal fun formatBytes(bytes: Long): String {
    if (bytes < 1024) return "$bytes B"
    val units = arrayOf("KB", "MB", "GB", "TB")
    var value = bytes.toDouble()
    var unit = -1
    while (value >= 1024 && unit < units.lastIndex) {
        value /= 1024.0
        unit++
    }
    val rounded = round(value * 10.0) / 10.0
    return "$rounded ${units[unit]}"
}

internal fun formatEta(etaMs: Long): String {
    val seconds = (etaMs / 1000.0).coerceAtLeast(0.0)
    return if (seconds < 60) {
        "${round(seconds).toInt()}s"
    } else {
        val minutes = (seconds / 60.0)
        val rounded = round(minutes * 10.0) / 10.0
        "${rounded}m"
    }
}
