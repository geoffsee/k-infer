package org.gsio.kkt

import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application

fun main() {
    val server = ServerBootstrap()
    try {
        server.ensureRunning()
    } catch (error: Exception) {
        System.err.println("Failed to start chat server: ${error.message}")
        throw error
    }
    Runtime.getRuntime().addShutdownHook(Thread { server.close() })

    application {
        Window(
            onCloseRequest = {
                server.close()
                exitApplication()
            },
            title = "Chat",
        ) {
            App()
        }
    }
}
