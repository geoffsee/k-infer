package org.gsio.kkt

import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.window.ApplicationScope
import androidx.compose.ui.window.Notification
import androidx.compose.ui.window.Tray
import androidx.compose.ui.window.TrayState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.awt.Desktop
import java.awt.Toolkit
import java.awt.datatransfer.StringSelection
import java.awt.desktop.AppReopenedListener

internal fun ServiceEvent.toNotification() =
    Notification(APP_TITLE, message, if (isProblem) Notification.Type.Warning else Notification.Type.Info)

internal fun copyToClipboard(text: String) {
    Toolkit.getDefaultToolkit().systemClipboard.setContents(StringSelection(text), null)
}

/** Runs menu commands off the UI thread and refreshes the status afterwards. */
@Suppress("LongParameterList") // Each collaborator is swapped out in tests.
internal class DesktopTrayCommands(
    private val scope: CoroutineScope,
    private val controller: ServerController?,
    private val probe: ServiceProbe,
    private val trayState: TrayState,
    private val refresh: () -> Unit,
    private val exit: () -> Unit,
    private val copy: (String) -> Unit = ::copyToClipboard,
) : TrayCommands {
    override fun startServer() = runServer { ensureRunning() }

    override fun stopServer() = runServer { stop() }

    override fun restartServer() = runServer { restart() }

    override fun controlGateway(action: String) {
        scope.launch(Dispatchers.IO) {
            if (!probe.control(action)) notify("The server refused the gateway $action request.")
            refresh()
        }
    }

    override fun copyApiUrl(url: String) {
        copy(url)
        notify("API URL copied to the clipboard.")
    }

    override fun quit() {
        controller?.close()
        exit()
    }

    private fun runServer(action: ServerController.() -> Unit) {
        val server = controller ?: return
        scope.launch(Dispatchers.IO) {
            refresh()
            // The controller records the failure; the poller reports it.
            runCatching { server.action() }.onFailure { System.err.println("server action failed: ${it.message}") }
            refresh()
        }
    }

    private fun notify(message: String) = trayState.sendNotification(Notification(APP_TITLE, message))
}

@Composable
internal fun ApplicationScope.DesktopTray(
    state: TrayAppState,
    trayState: TrayState,
) {
    Tray(
        state = trayState,
        icon = KInferIcon(state.indicator),
        tooltip = state.tooltip,
        onAction = state::showWindow,
        menu = {
            state.menuItems.forEach { item ->
                when (item) {
                    is TrayMenuItem.Action -> Item(item.label, enabled = item.enabled, onClick = item.onClick)
                    is TrayMenuItem.Label -> Item(item.text, enabled = false, onClick = {})
                    TrayMenuItem.Separator -> Separator()
                }
            }
        },
    )
}

/** Clicking the Dock icon brings back a window that was closed to the tray. */
@Composable
internal fun ReopenFromDock(onReopen: () -> Unit) {
    DisposableEffect(Unit) {
        val desktop =
            (if (Desktop.isDesktopSupported()) Desktop.getDesktop() else null)
                ?.takeIf { it.isSupported(Desktop.Action.APP_EVENT_REOPENED) }
        val listener = AppReopenedListener { onReopen() }
        desktop?.addAppEventListener(listener)
        onDispose { desktop?.removeAppEventListener(listener) }
    }
}
