package org.gsio.kkt

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

fun main() = application {
    val server = remember { ServerBootstrap() }
    var phase by remember { mutableStateOf(BootPhase.Starting) }
    var status by remember { mutableStateOf("Starting chat server…") }
    var error by remember { mutableStateOf<String?>(null) }
    var bootGeneration by remember { mutableStateOf(0) }
    val scope = rememberCoroutineScope()

    LaunchedEffect(bootGeneration) {
        phase = BootPhase.Starting
        error = null
        status = "Starting chat server…"
        try {
            withContext(Dispatchers.IO) {
                server.ensureRunning { message -> status = message }
            }
            phase = BootPhase.Ready
        } catch (t: Throwable) {
            val (msg, hint) = ConnectionHints.forThrowable(t)
            error = "$msg\n$hint"
            phase = BootPhase.Failed
        }
    }

    Runtime.getRuntime().addShutdownHook(Thread { server.close() })

    Window(
        onCloseRequest = {
            server.close()
            exitApplication()
        },
        title = "k-infer",
    ) {
        MaterialTheme {
            when (phase) {
                BootPhase.Starting -> BootScreen(status = status, error = null, onRetry = null)
                BootPhase.Failed -> BootScreen(
                    status = status,
                    error = error,
                    onRetry = {
                        scope.launch { bootGeneration += 1 }
                    },
                )
                BootPhase.Ready -> App()
            }
        }
    }
}

private enum class BootPhase { Starting, Ready, Failed }

@androidx.compose.runtime.Composable
private fun BootScreen(status: String, error: String?, onRetry: (() -> Unit)?) {
    Column(
        modifier = Modifier.fillMaxSize().padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("k-infer", style = MaterialTheme.typography.headlineMedium)
        if (error == null) {
            CircularProgressIndicator()
        }
        Text(status)
        error?.let {
            Text(it, color = MaterialTheme.colorScheme.error)
            if (onRetry != null) {
                Button(onClick = onRetry) { Text("Retry") }
            }
        }
    }
}
