package org.gsio.kkt

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

internal const val APP_TITLE = "k-infer"

/** A tray menu entry, kept as data so tests can find and trigger items without a real tray. */
internal sealed interface TrayMenuItem {
    data class Action(
        val label: String,
        val enabled: Boolean = true,
        val onClick: () -> Unit,
    ) : TrayMenuItem

    /** A status line that cannot be clicked. */
    data class Label(
        val text: String,
    ) : TrayMenuItem

    data object Separator : TrayMenuItem
}

/** What menu items do, implemented by the running app. */
internal interface TrayCommands {
    fun startServer()

    fun stopServer()

    fun restartServer()

    fun controlGateway(action: String)

    fun copyApiUrl(url: String)

    fun quit()
}

internal enum class Indicator { HEALTHY, LOCAL, BUSY, ERROR }

internal fun indicatorFor(snapshot: DesktopServiceSnapshot): Indicator {
    val gateway = snapshot.gateway?.takeIf { it.enabled }?.state
    val stopped = snapshot.server == ServerState.STOPPED || snapshot.server == ServerState.FAILED
    val starting = snapshot.server == ServerState.STARTING || snapshot.modelLoading
    return when {
        stopped || snapshot.loadFailed || gateway == "FATAL" -> Indicator.ERROR
        starting || gateway == "CONNECTING" || gateway == "RECONNECTING" -> Indicator.BUSY
        gateway == "CONNECTED" -> Indicator.HEALTHY
        else -> Indicator.LOCAL
    }
}

internal fun serverStatusLine(snapshot: DesktopServiceSnapshot): String {
    val state =
        when (snapshot.server) {
            ServerState.STARTING -> "Starting…"
            ServerState.RUNNING -> "Running"
            ServerState.STOPPED -> "Stopped"
            ServerState.FAILED -> "Failed"
        }
    val model = modelDescription(snapshot)
    val where = if (snapshot.ownership == Ownership.REMOTE) "Remote server" else "Server"
    return "$where: $state" + (model?.let { " · $it" } ?: "")
}

private fun modelDescription(snapshot: DesktopServiceSnapshot): String? {
    val name = snapshot.modelName?.takeIf { it.isNotBlank() && snapshot.server == ServerState.RUNNING } ?: return null
    return when {
        snapshot.modelLoading -> "loading $name" + (snapshot.loadPercent?.let { " $it%" } ?: "")
        snapshot.loadFailed -> "$name failed to load"
        snapshot.modelReady == false -> "$name not ready"
        else -> name
    }
}

/** Null when gateway join is not configured. */
internal fun gatewayStatusLine(snapshot: DesktopServiceSnapshot): String? {
    val gateway = snapshot.gateway?.takeIf { it.enabled } ?: return null
    val state =
        when (gateway.state) {
            "CONNECTING" -> "Connecting…"
            "CONNECTED" -> "Connected"
            "RECONNECTING" -> "Reconnecting (attempt ${gateway.reconnectAttempts})…"
            "STOPPED" -> "Paused"
            "FATAL" -> "Error" + (gateway.lastError?.let { " ($it)" } ?: "")
            else -> gateway.state
        }
    return "Gateway: $state" + (gateway.instanceName?.let { " · $it" } ?: "")
}

/** Window and tray behaviour, free of Compose window APIs so it can be unit tested. */
internal class TrayAppState(
    private val traySupported: Boolean,
    private val commands: TrayCommands,
) {
    var isWindowVisible by mutableStateOf(true)
        private set

    var snapshot by mutableStateOf(DesktopServiceSnapshot())

    val indicator: Indicator get() = indicatorFor(snapshot)

    val tooltip: String
        get() = listOfNotNull(APP_TITLE, serverStatusLine(snapshot), gatewayStatusLine(snapshot)).joinToString(" — ")

    val menuItems: List<TrayMenuItem>
        get() {
            val current = snapshot
            return buildList {
                add(TrayMenuItem.Label(serverStatusLine(current)))
                gatewayStatusLine(current)?.let { add(TrayMenuItem.Label(it)) }
                add(TrayMenuItem.Action(if (isWindowVisible) "Hide Chat" else "Show Chat", onClick = ::toggleWindow))
                add(TrayMenuItem.Action("Copy Local API URL") { commands.copyApiUrl(current.apiBaseUrl) })
                add(TrayMenuItem.Separator)
                if (current.ownership != Ownership.REMOTE) {
                    addAll(serverItems(current))
                    addAll(gatewayItems(current))
                    add(TrayMenuItem.Separator)
                }
                add(TrayMenuItem.Action("Quit k-infer", onClick = commands::quit))
            }
        }

    private fun serverItems(current: DesktopServiceSnapshot): List<TrayMenuItem> {
        // A running server this app did not spawn is never stopped from here.
        if (current.server == ServerState.RUNNING && current.ownership == Ownership.ATTACHED) {
            return listOf(TrayMenuItem.Label("Server controls: Attached (external)"))
        }
        val down = current.server == ServerState.STOPPED || current.server == ServerState.FAILED
        val owned = current.ownership == Ownership.OWNED
        return listOf(
            TrayMenuItem.Action("Start Server", enabled = down, onClick = commands::startServer),
            TrayMenuItem.Action("Stop Server", enabled = owned || current.server == ServerState.STARTING, commands::stopServer),
            TrayMenuItem.Action("Restart Server", enabled = owned && current.server != ServerState.STARTING, commands::restartServer),
        )
    }

    private fun gatewayItems(current: DesktopServiceSnapshot): List<TrayMenuItem> {
        val gateway = current.gateway?.takeIf { it.enabled } ?: return emptyList()
        val paused = gateway.state == "STOPPED"
        return listOf(
            TrayMenuItem.Action("Reconnect Gateway", enabled = !paused) { commands.controlGateway("reconnect") },
            TrayMenuItem.Action(if (paused) "Resume Gateway Join" else "Pause Gateway Join") {
                commands.controlGateway(if (paused) "resume" else "pause")
            },
        )
    }

    fun toggleWindow() {
        isWindowVisible = !isWindowVisible
    }

    fun showWindow() {
        isWindowVisible = true
    }

    // With a tray, closing the window hides it; without one there is no way back, so quit.
    fun onWindowCloseRequest() {
        if (traySupported) isWindowVisible = false else commands.quit()
    }
}
