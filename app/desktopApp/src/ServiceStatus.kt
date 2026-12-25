package org.gsio.kkt

import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withTimeoutOrNull

private const val ACTIVE_POLL_MS = 3_000L
private const val MAX_POLL_MS = 15_000L
private const val MISSES_BEFORE_DOWN = 2
private const val MAX_BACKOFF_SHIFT = 3

internal enum class ServerState { STARTING, RUNNING, STOPPED, FAILED }

internal enum class Ownership { OWNED, ATTACHED, REMOTE }

/** Everything the tray shows, as one immutable value. */
internal data class DesktopServiceSnapshot(
    val server: ServerState = ServerState.STARTING,
    val ownership: Ownership = Ownership.ATTACHED,
    val apiBaseUrl: String = "http://localhost:8080/v1",
    val modelName: String? = null,
    val modelReady: Boolean? = null,
    val modelLoading: Boolean = false,
    val loadPercent: Int? = null,
    val loadFailed: Boolean = false,
    val gateway: GatewayStatusResponse? = null,
    val stoppedByUser: Boolean = false,
)

internal fun apiBaseUrl(serverUrl: String): String = serverUrl.trimEnd('/').removeSuffix("/v1") + "/v1"

/** The next snapshot from one poll. [misses] counts consecutive failed health checks. */
internal fun nextSnapshot(
    previous: DesktopServiceSnapshot,
    health: ServerHealthResponse?,
    gateway: GatewayStatusResponse?,
    process: ProcessView,
    misses: Int,
): DesktopServiceSnapshot {
    val remote = previous.ownership == Ownership.REMOTE
    val ownership =
        when {
            remote -> Ownership.REMOTE
            process.owned -> Ownership.OWNED
            else -> Ownership.ATTACHED
        }
    val base = DesktopServiceSnapshot(ownership = ownership, apiBaseUrl = previous.apiBaseUrl, stoppedByUser = process.stoppedByUser)
    if (health != null) {
        val load = health.modelLoad
        return base.copy(
            server = ServerState.RUNNING,
            modelName = health.modelName ?: load?.modelName,
            modelReady = health.modelReady,
            modelLoading = load?.state == "loading",
            loadPercent = load?.percent,
            loadFailed = load?.state == "failed",
            gateway = gateway,
        )
    }
    return when {
        process.starting -> {
            base.copy(server = ServerState.STARTING)
        }

        process.failed -> {
            base.copy(server = ServerState.FAILED)
        }

        // One slow answer, for example during a model load, is not an outage.
        previous.server == ServerState.RUNNING && misses < MISSES_BEFORE_DOWN && !process.stoppedByUser -> {
            previous.copy(ownership = ownership)
        }

        else -> {
            base.copy(server = ServerState.STOPPED)
        }
    }
}

/** Polls the server and publishes [snapshot], reporting meaningful changes to [onEvent]. */
internal class ServiceStatusPoller(
    private val probe: ServiceProbe,
    serverUrl: String,
    remote: Boolean,
    private val process: () -> ProcessView = { ProcessView() },
    private val events: ServiceEventDetector = ServiceEventDetector(),
    private val onEvent: (ServiceEvent) -> Unit = {},
) {
    private val mutable =
        MutableStateFlow(
            DesktopServiceSnapshot(
                ownership = if (remote) Ownership.REMOTE else Ownership.ATTACHED,
                apiBaseUrl = apiBaseUrl(serverUrl),
            ),
        )
    val snapshot: StateFlow<DesktopServiceSnapshot> = mutable.asStateFlow()
    private val wake = Channel<Unit>(Channel.CONFLATED)
    private var misses = 0

    /** Polls again now, for example after a menu action. */
    fun refresh() {
        wake.trySend(Unit)
    }

    suspend fun pollOnce() {
        val health = probe.health()
        misses = if (health == null) misses + 1 else 0
        val gateway = if (health == null) null else probe.gateway()
        val previous = mutable.value
        val next = nextSnapshot(previous, health, gateway, process(), misses)
        mutable.value = next
        events.detect(previous, next).forEach(onEvent)
    }

    /** Every few seconds while active, backing off while nothing answers. */
    fun nextDelayMs(): Long =
        when (mutable.value.server) {
            ServerState.RUNNING, ServerState.STARTING -> ACTIVE_POLL_MS
            else -> minOf(ACTIVE_POLL_MS shl minOf(misses, MAX_BACKOFF_SHIFT), MAX_POLL_MS)
        }

    suspend fun run() {
        while (true) {
            pollOnce()
            withTimeoutOrNull(nextDelayMs()) { wake.receive() }
        }
    }
}
