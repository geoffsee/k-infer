package org.gsio.kkt

private const val EVENT_COOLDOWN_MS = 30_000L
private const val GATEWAY_CONNECTED = "CONNECTED"

internal enum class ServiceEvent(
    val message: String,
    val isProblem: Boolean = false,
) {
    SERVER_READY("Local server is ready."),
    SERVER_FAILED("Local server failed to start or exited.", isProblem = true),
    SERVER_STOPPED("Server stopped responding.", isProblem = true),
    MODEL_READY("Model finished loading."),
    MODEL_FAILED("Model failed to load.", isProblem = true),
    GATEWAY_CONNECTED("Gateway connected."),
    GATEWAY_DISCONNECTED("Gateway disconnected. Reconnecting…", isProblem = true),
    GATEWAY_FATAL("Gateway join stopped with an error.", isProblem = true),
}

/** Edge-triggered: an event fires when a state is entered, at most once per cooldown. */
internal class ServiceEventDetector(
    private val clock: () -> Long = System::currentTimeMillis,
    private val cooldownMs: Long = EVENT_COOLDOWN_MS,
) {
    private val lastSent = mutableMapOf<ServiceEvent, Long>()

    fun detect(
        previous: DesktopServiceSnapshot,
        next: DesktopServiceSnapshot,
    ): List<ServiceEvent> {
        val now = clock()
        return (serverEvents(previous, next) + gatewayEvents(previous.gateway?.state, next.gateway?.state))
            .filter { event -> lastSent[event]?.let { now - it >= cooldownMs } ?: true }
            .onEach { lastSent[it] = now }
    }

    private fun serverEvents(
        previous: DesktopServiceSnapshot,
        next: DesktopServiceSnapshot,
    ): List<ServiceEvent> {
        val entered = previous.server != next.server
        val wasRunning = previous.server == ServerState.RUNNING
        val waitingForModel = previous.modelLoading || previous.modelReady == false
        return listOfNotNull(
            ServiceEvent.SERVER_READY.takeIf { entered && next.server == ServerState.RUNNING },
            ServiceEvent.SERVER_FAILED.takeIf { entered && next.server == ServerState.FAILED },
            ServiceEvent.SERVER_STOPPED.takeIf { wasRunning && next.server == ServerState.STOPPED && !next.stoppedByUser },
            ServiceEvent.MODEL_READY.takeIf { waitingForModel && next.modelReady == true },
            ServiceEvent.MODEL_FAILED.takeIf { next.loadFailed && !previous.loadFailed },
        )
    }

    private fun gatewayEvents(
        previous: String?,
        next: String?,
    ): List<ServiceEvent> {
        if (previous == next) return emptyList()
        return listOfNotNull(
            ServiceEvent.GATEWAY_CONNECTED.takeIf { next == GATEWAY_CONNECTED },
            // RECONNECTING is failure driven; a pause or a manual reconnect passes through other states.
            ServiceEvent.GATEWAY_DISCONNECTED.takeIf { previous == GATEWAY_CONNECTED && next == "RECONNECTING" },
            ServiceEvent.GATEWAY_FATAL.takeIf { next == "FATAL" },
        )
    }
}
