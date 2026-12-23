package org.gsio.kkt

import androidx.compose.runtime.remember
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import java.nio.file.Path

private const val SERVER_URL = "K_INFER_SERVER_URL"

internal fun desktopServerUrl(
    overrideUrl: String? = System.getenv(SERVER_URL),
    root: Path? = ServerBootstrap.findProjectRoot(),
): String? {
    val url =
        overrideUrl ?: root?.let {
            val values = mutableMapOf<String, String>()
            ServerBootstrap.loadDotEnv(it.resolve(".env.secrets"), values)
            values[SERVER_URL]
        }
    return url?.trim()?.trimEnd('/')?.ifBlank { null }
}

fun main() =
    application {
        val url = remember { desktopServerUrl() }
        val server = remember { if (url == null) ServerBootstrap() else null }
        if (server != null) ServerLifecycle(server)
        Window(
            onCloseRequest = {
                server?.close()
                exitApplication()
            },
            title = if (url == null) "k-infer" else "k-infer — $url",
        ) {
            if (server == null) {
                val client = remember { ChatClient(requireNotNull(url)) }
                ModelLoadGate(chatClient = client, onReady = { App(client) })
            } else {
                val state = remember { DesktopBootState() }
                DesktopContent(state, server::ensureRunning)
            }
        }
    }
