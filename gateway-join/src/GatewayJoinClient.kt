package org.gsio.kkt.join

import io.ktor.client.HttpClient
import io.ktor.client.engine.cio.CIO
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.websocket.DefaultClientWebSocketSession
import io.ktor.client.plugins.websocket.WebSockets
import io.ktor.client.plugins.websocket.webSocketSession
import io.ktor.client.request.header
import io.ktor.http.HttpHeaders
import io.ktor.websocket.Frame
import io.ktor.websocket.readText
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.serialization.json.JsonObject
import org.slf4j.LoggerFactory
import java.io.IOException
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

private const val MILLIS_PER_SECOND = 1000L
private const val CONNECT_TIMEOUT_MILLIS = 30_000L
private const val CODE_POLICY_VIOLATION: Short = 1008
private const val CODE_REPLACED: Short = 4001
private const val CODE_SESSION_EXPIRED: Short = 4401
private val closeReasonTimeout = 5.seconds
private val defaultConnectTimeout = CONNECT_TIMEOUT_MILLIS.milliseconds

/** Reconnect and reporting cadence. */
data class JoinTimings(
    val reportInterval: Duration = 60.seconds,
    val initialBackoff: Duration = 1.seconds,
    val maxBackoff: Duration = 30.seconds,
    val connectTimeout: Duration = defaultConnectTimeout,
)

/** Awaits [block] until [timeout], converting a local timeout into a retryable [IOException]. */
internal suspend fun <T> withConnectTimeout(
    timeout: Duration,
    block: suspend () -> T,
): T = withTimeoutOrNull(timeout) { block() } ?: throw HandshakeTimeoutException()

internal class HandshakeTimeoutException : IOException("websocket handshake timed out")

/** The gateway closed the tunnel in a way that must not be retried. */
class FatalCloseException(
    val code: Short,
) : IllegalStateException("fatal websocket close ($code)")

/**
 * Connects a local OpenAI-compatible server to the Edge Gateway over an outbound WebSocket and
 * serves the HTTP requests tunneled through it.
 */
class GatewayJoinClient(
    private val options: JoinOptions,
    private val timings: JoinTimings = JoinTimings(),
) {
    private val log = LoggerFactory.getLogger(GatewayJoinClient::class.java)

    private val tracker = JoinStatusTracker(options.name)

    /** Live connection state, safe to show to users. */
    val status: StateFlow<GatewayJoinSnapshot> get() = tracker.status

    /**
     * Runs the reconnect loop until cancelled. Throws only on unrecoverable errors: invalid
     * options, a rejected bootstrap token, or a fatal close code.
     */
    suspend fun run() {
        tracker.connecting()
        try {
            attempt {
                options.validate()
                val instanceId = resolveInstanceId(options)
                createHttpClient().use { http -> reconnectLoop(Tunnel(http, instanceId)) }
            }.onFailure(tracker::fatal).getOrThrow()
        } finally {
            tracker.stopped()
        }
    }

    private fun createHttpClient(): HttpClient {
        val timeoutMillis = options.upstreamTimeoutSeconds * MILLIS_PER_SECOND
        return HttpClient(CIO) {
            engine { requestTimeout = 0 }
            followRedirects = false
            install(HttpTimeout) {
                requestTimeoutMillis = timeoutMillis
                socketTimeoutMillis = timeoutMillis
                connectTimeoutMillis = CONNECT_TIMEOUT_MILLIS
            }
            install(WebSockets)
        }
    }

    private class Tunnel(
        val http: HttpClient,
        val instanceId: String,
    )

    private suspend fun reconnectLoop(tunnel: Tunnel) {
        val credentials = GatewayCredentials(tunnel.http, options, tunnel.instanceId)
        val reporter = StatusReporter(tunnel.http, options)
        val proxy = UpstreamProxy(tunnel.http, options)
        var backoff = timings.initialBackoff
        while (true) {
            tracker.connecting()
            attempt {
                val socket = connect(tunnel, credentials)
                serve(socket, reporter, proxy, credentials)
            }.onSuccess { backoff = timings.initialBackoff }
                .onFailure { failure ->
                    log.error("connect failed: {}", failure.message)
                    credentials.invalidate()
                    val dead = failure is CredentialsException && failure.bootstrapRejected
                    if (dead || failure is FatalCloseException) throw failure
                    tracker.retrying(failure)
                }.onSuccess { tracker.retrying(null) }
            log.info("reconnecting in {}", backoff)
            delay(backoff)
            backoff = minOf(backoff * 2, timings.maxBackoff)
        }
    }

    private suspend fun connect(
        tunnel: Tunnel,
        credentials: GatewayCredentials,
    ): DefaultClientWebSocketSession {
        val token = credentials.sessionToken()
        log.info("connecting")
        return withConnectTimeout(timings.connectTimeout) {
            tunnel.http.webSocketSession(joinUrl(options.gatewayUrl, tunnel.instanceId, options.name)) {
                header(HttpHeaders.Authorization, "Bearer $token")
                options.name?.let { header("X-Instance-Name", it) }
            }
        }
    }

    private suspend fun serve(
        socket: DefaultClientWebSocketSession,
        reporter: StatusReporter,
        proxy: UpstreamProxy,
        credentials: GatewayCredentials,
    ) {
        tracker.connected()
        try {
            attempt {
                coroutineScope {
                    // Sends run beside the reader: a send can suspend forever once the peer has closed,
                    // and only the reader notices that.
                    launch { greetAndReport(socket, reporter) }
                    receive(socket, proxy)
                    // Ends reporting and abandons requests whose replies can no longer be delivered.
                    coroutineContext.cancelChildren()
                }
            }.onFailure { log.error("socket error: {}", it.message) }
            handleClose(socket, credentials)
        } finally {
            socket.cancel()
        }
    }

    private suspend fun CoroutineScope.receive(
        socket: DefaultClientWebSocketSession,
        proxy: UpstreamProxy,
    ) {
        for (frame in socket.incoming) {
            if (frame is Frame.Text) dispatch(socket, proxy, frame.readText())
        }
    }

    private fun CoroutineScope.dispatch(
        socket: DefaultClientWebSocketSession,
        proxy: UpstreamProxy,
        text: String,
    ) {
        val message = attempt { protocolJson.parseToJsonElement(text) as JsonObject }.getOrNull()
        when (message?.string("type")) {
            "welcome" -> {
                message.string("instanceId")?.let { log.info("instance id {}", it) }
            }

            "http_request" -> {
                val request = TunnelRequest.from(message)
                if (request == null) {
                    log.error("message error: http_request missing id")
                } else {
                    launch {
                        attempt { socket.send(proxy.forward(request)) }
                            .onFailure { log.error("reply failed: {}", it.message) }
                    }
                }
            }

            null -> {
                log.error("message error: not a protocol message")
            }
        }
    }

    private suspend fun greetAndReport(
        socket: DefaultClientWebSocketSession,
        reporter: StatusReporter,
    ) {
        attempt { socket.send(ControlMessage.Hello(options.name)) }
            .onSuccess { log.info("connected") }
            .onFailure { log.warn("hello failed: {}", it.message) }
        while (socket.isActive) {
            attempt { reporter.reports().forEach { socket.send(it) } }
                .onFailure { log.warn("status report failed: {}", it.message) }
            delay(timings.reportInterval)
        }
    }

    private suspend fun handleClose(
        socket: DefaultClientWebSocketSession,
        credentials: GatewayCredentials,
    ) {
        val reason = attempt { withTimeoutOrNull(closeReasonTimeout) { socket.closeReason.await() } }.getOrNull()
        tracker.closed(reason?.code)
        val code = reason?.code ?: return log.warn("closed (stream end)")
        log.warn("closed: code={} reason={}", code, reason.message)
        if (code == CODE_SESSION_EXPIRED) credentials.invalidate()
        if (code == CODE_POLICY_VIOLATION || code == CODE_REPLACED) throw FatalCloseException(code)
    }

    private suspend fun DefaultClientWebSocketSession.send(message: ControlMessage) = send(Frame.Text(message.encode()))
}
