package org.gsio.kkt.server

import io.ktor.server.application.ApplicationStopping
import io.ktor.server.application.ServerReady
import io.ktor.server.engine.EmbeddedServer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import org.gsio.kkt.GatewayStatusResponse
import org.gsio.kkt.join.GatewayJoinClient
import org.gsio.kkt.join.GatewayJoinSnapshot
import org.gsio.kkt.join.GatewayJoinState
import org.gsio.kkt.join.JoinOptions
import org.slf4j.LoggerFactory
import java.nio.file.Path

/** Join options for the co-hosted client, or null when unconfigured or `GATEWAY_JOIN=off`. */
internal fun embeddedJoinOptions(
    port: Int,
    environment: Map<String, String> = System.getenv(),
    workingDirectory: Path = Path.of(System.getProperty("user.dir")),
): JoinOptions? {
    if (environment["GATEWAY_JOIN"]?.lowercase() in setOf("off", "false", "0")) return null
    // The default LOCAL_BASE is this server; an explicit environment or file value still wins.
    return JoinOptions.fromEnv(
        environment = environment,
        workingDirectory = workingDirectory,
        defaultLocalBase = "http://127.0.0.1:$port",
    )
}

/** One run of the join client. */
internal class GatewayJoinSession(
    val status: StateFlow<GatewayJoinSnapshot>,
    val run: suspend () -> Unit,
)

private fun clientSession(options: JoinOptions): GatewayJoinSession {
    val client = GatewayJoinClient(options)
    return GatewayJoinSession(client.status) { client.run() }
}

/** Owns the co-hosted join client so it can be observed, paused, resumed and reconnected. */
internal class GatewayJoinController(
    private val options: JoinOptions?,
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO),
    private val newSession: (JoinOptions) -> GatewayJoinSession = ::clientSession,
) {
    private val log = LoggerFactory.getLogger("org.gsio.kkt.server.GatewayJoin")
    private var session: GatewayJoinSession? = null
    private var job: Job? = null
    private var paused = false
    private var lastConnectedAtMs: Long? = null

    val enabled: Boolean get() = options != null

    @Synchronized
    fun start() {
        if (!paused && job?.isActive != true) launchSession()
    }

    @Synchronized
    fun pause() {
        paused = true
        job?.cancel()
    }

    @Synchronized
    fun resume() {
        paused = false
        start()
    }

    @Synchronized
    fun reconnect() {
        paused = false
        launchSession()
    }

    fun shutdown() = scope.cancel()

    @Synchronized
    fun snapshot(): GatewayStatusResponse {
        val configured = options ?: return GatewayStatusResponse()
        val current = session?.status?.value
        val state =
            when {
                paused || current == null -> GatewayJoinState.STOPPED

                // Launched, but the client has not reported yet.
                current.state == GatewayJoinState.STOPPED && job?.isActive == true -> GatewayJoinState.CONNECTING

                else -> current.state
            }
        return GatewayStatusResponse(
            enabled = true,
            state = state.name,
            instanceName = configured.name,
            reconnectAttempts = if (paused) 0 else current?.reconnectAttempts ?: 0,
            lastConnectedAtMs = current?.lastConnectedAtMs ?: lastConnectedAtMs,
            lastError = if (paused) null else current?.lastError,
        )
    }

    private fun launchSession() {
        val configured = options ?: return
        val previous = job
        previous?.cancel()
        lastConnectedAtMs = session?.status?.value?.lastConnectedAtMs ?: lastConnectedAtMs
        val next = newSession(configured)
        session = next
        job =
            scope.launch {
                // Two tunnels with one instance id would get each other replaced by the gateway.
                previous?.join()
                // A join failure must not take the local server down.
                runCatching { next.run() }
                    .onFailure { if (it !is CancellationException) log.error("gateway join stopped: {}", it.message) }
            }
    }
}

/** Starts the gateway join client once the server is listening and stops it with the server. */
internal fun EmbeddedServer<*, *>.runGatewayJoin(controller: GatewayJoinController) {
    monitor.subscribe(ServerReady) { controller.start() }
    monitor.subscribe(ApplicationStopping) { controller.shutdown() }
}
