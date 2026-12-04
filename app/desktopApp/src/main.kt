package org.gsio.kkt

import androidx.compose.runtime.remember
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application

fun main() =
    application {
        val server = remember { ServerBootstrap() }
        val state = remember { DesktopBootState() }
        ServerLifecycle(server)
        Window(
            onCloseRequest = {
                server.close()
                exitApplication()
            },
            title = "k-infer",
        ) {
            DesktopContent(state, server::ensureRunning)
        }
    }
