package org.gsio.kkt

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.window.ApplicationScope
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.isTraySupported
import androidx.compose.ui.window.rememberTrayState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.nio.file.Path

private const val SERVER_URL = "K_INFER_SERVER_URL"
private const val LOCAL_SERVER = "http://localhost:8080"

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

fun main() {
    val lock = SingleInstanceLock.acquire()
    if (lock == null) {
        System.err.println("k-infer is already running. Use its icon in the menu bar.")
        return
    }
    lock.use { application { KInferDesktop() } }
}

@Composable
private fun ApplicationScope.KInferDesktop() {
    val bundle = remember { BundledServer.find() }
    // A packaged app has no checkout, so its data directory supplies .env.secrets.
    val url = remember { desktopServerUrl(root = ServerBootstrap.findProjectRoot() ?: bundle?.dataDir) }
    val controller = remember { if (url == null) ServerController(ServerBootstrap(bundle = bundle)) else null }
    if (controller != null) ServerLifecycle(controller)

    val scope = rememberCoroutineScope()
    val trayState = rememberTrayState()
    val bootState = remember { DesktopBootState() }
    val probe = remember { HttpServiceProbe(url ?: LOCAL_SERVER) }
    val poller =
        remember {
            ServiceStatusPoller(
                probe = probe,
                serverUrl = url ?: LOCAL_SERVER,
                remote = url != null,
                process = { controller?.view() ?: ProcessView() },
                onEvent = { if (isTraySupported) trayState.sendNotification(it.toNotification()) },
            )
        }
    val state =
        remember {
            val commands = DesktopTrayCommands(scope, controller, probe, trayState, poller::refresh, ::exitApplication)
            TrayAppState(isTraySupported, commands)
        }

    if (isTraySupported) {
        LaunchedEffect(poller) {
            launch(Dispatchers.IO) { poller.run() }
            poller.snapshot.collect {
                state.snapshot = it
                // A server started from the tray clears the window's failure screen.
                if (it.server == ServerState.RUNNING && bootState.phase == BootPhase.Failed) bootState.phase = BootPhase.WaitingModel
            }
        }
        DesktopTray(state, trayState)
        ReopenFromDock(state::showWindow)
    }

    Window(
        onCloseRequest = state::onWindowCloseRequest,
        visible = state.isWindowVisible,
        title = if (url == null) APP_TITLE else "k-infer — $url",
        icon = remember { KInferIcon() },
    ) {
        if (controller == null) {
            val client = remember { ChatClient(requireNotNull(url)) }
            ModelLoadGate(chatClient = client, onReady = { App(client) })
        } else {
            DesktopContent(bootState, controller::ensureRunning)
        }
    }
}
