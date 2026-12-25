package org.gsio.kkt.server

import io.ktor.server.application.ApplicationStopping
import io.ktor.server.application.ServerReady
import io.ktor.server.engine.EmbeddedServer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.gsio.kkt.join.GatewayJoinClient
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

/** Starts the gateway join client once the server is listening and stops it with the server. */
internal fun EmbeddedServer<*, *>.runGatewayJoin(options: JoinOptions) {
    val log = LoggerFactory.getLogger("org.gsio.kkt.server.GatewayJoin")
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    monitor.subscribe(ServerReady) {
        scope.launch {
            // A join failure must not take the local server down.
            runCatching { GatewayJoinClient(options).run() }
                .onFailure { log.error("gateway join stopped: {}", it.message) }
        }
    }
    monitor.subscribe(ApplicationStopping) { scope.cancel() }
}
