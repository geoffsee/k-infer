package org.gsio.kkt

import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

fun main() =
    application {
        val server = remember { ServerBootstrap() }
        var phase by remember { mutableStateOf(BootPhase.StartingServer) }
        var status by remember { mutableStateOf("Starting chat server…") }
        var error by remember { mutableStateOf<String?>(null) }
        var bootGeneration by remember { mutableStateOf(0) }
        val chatClient = remember { ChatClient() }
        val scope = rememberCoroutineScope()

        LaunchedEffect(bootGeneration) {
            phase = BootPhase.StartingServer
            error = null
            status = "Starting chat server…"
            try {
                withContext(Dispatchers.IO) {
                    server.ensureRunning { message -> status = message }
                }
                phase = BootPhase.WaitingModel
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
                    BootPhase.StartingServer -> {
                        ModelLoadGateScreen(
                            title = "k-infer",
                            progress =
                                ModelLoadProgress(
                                    state = "loading",
                                    message = status,
                                    percent = null,
                                ),
                            waitingServer = true,
                            error = null,
                            onCancel = null,
                            onRetry = null,
                            onContinueAnyway = null,
                        )
                    }

                    BootPhase.Failed -> {
                        ModelLoadGateScreen(
                            title = "k-infer",
                            progress = null,
                            waitingServer = false,
                            error = error,
                            onCancel = null,
                            onRetry = { scope.launch { bootGeneration += 1 } },
                            onContinueAnyway = null,
                        )
                    }

                    BootPhase.WaitingModel -> {
                        ModelLoadGate(
                            chatClient = chatClient,
                            allowContinueOnFailure = true,
                            onReady = { App(chatClient = chatClient) },
                        )
                    }
                }
            }
        }
    }

private enum class BootPhase { StartingServer, WaitingModel, Failed }
