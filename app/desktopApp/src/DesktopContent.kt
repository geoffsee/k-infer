package org.gsio.kkt

import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember

/** Stops an owned server when the composition leaves or the JVM shuts down. */
@Composable
internal fun ServerLifecycle(
    server: AutoCloseable,
    runtime: Runtime = Runtime.getRuntime(),
) {
    DisposableEffect(server) {
        val hook = Thread { server.close() }
        runtime.addShutdownHook(hook)
        onDispose {
            // Removing a hook is rejected once JVM shutdown has started; the hook then closes the server.
            try {
                runtime.removeShutdownHook(hook)
            } catch (_: IllegalStateException) {
            }
            server.close()
        }
    }
}

@Composable
internal fun DesktopContent(
    state: DesktopBootState,
    ensureRunning: ((String) -> Unit) -> Unit,
    chatClient: ChatClient = remember { ChatClient() },
) {
    LaunchedEffect(state.generation) { state.start(ensureRunning) }
    DesktopBootContent(state, chatClient)
}

@Composable
internal fun DesktopBootContent(
    state: DesktopBootState,
    chatClient: ChatClient,
) {
    MaterialTheme {
        when (state.phase) {
            BootPhase.StartingServer -> {
                ModelLoadGateScreen(
                    title = "k-infer",
                    progress = ModelLoadProgress(state = "loading", message = state.status),
                    waitingServer = true,
                    error = null,
                )
            }

            BootPhase.Failed -> {
                ModelLoadGateScreen(
                    title = "k-infer",
                    progress = null,
                    waitingServer = false,
                    error = state.error,
                    actions = GateActions(onRetry = { state.generation += 1 }),
                )
            }

            BootPhase.WaitingModel -> {
                ModelLoadGate(
                    chatClient = chatClient,
                    allowContinueOnFailure = true,
                    onReady = { App(chatClient) },
                )
            }
        }
    }
}
