package org.gsio.kkt

internal class RecordingCommands : TrayCommands {
    val calls = mutableListOf<String>()

    override fun startServer() {
        calls += "start"
    }

    override fun stopServer() {
        calls += "stop"
    }

    override fun restartServer() {
        calls += "restart"
    }

    override fun controlGateway(action: String) {
        calls += action
    }

    override fun copyApiUrl(url: String) {
        calls += "copy $url"
    }

    override fun quit() {
        calls += "quit"
    }
}

internal fun TrayAppState.action(label: String) = menuItems.filterIsInstance<TrayMenuItem.Action>().single { it.label == label }

internal fun gatewayStatus(
    state: String,
    enabled: Boolean = true,
) = GatewayStatusResponse(enabled = enabled, state = state, instanceName = "desk", reconnectAttempts = 2, lastError = "connection_failed")

internal fun snapshot(
    server: ServerState = ServerState.RUNNING,
    ownership: Ownership = Ownership.OWNED,
    gateway: String? = null,
) = DesktopServiceSnapshot(server = server, ownership = ownership, gateway = gateway?.let { gatewayStatus(it) })
