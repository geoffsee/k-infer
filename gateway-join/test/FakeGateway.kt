package org.gsio.kkt.join

import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.install
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import io.ktor.server.request.receiveText
import io.ktor.server.response.header
import io.ktor.server.response.respondRedirect
import io.ktor.server.response.respondText
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import io.ktor.server.websocket.DefaultWebSocketServerSession
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.CloseReason
import io.ktor.websocket.Frame
import io.ktor.websocket.close
import io.ktor.websocket.readText
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.time.Duration.Companion.milliseconds

private const val HOUR_MILLIS = 3_600_000L
private const val POLL_MILLIS = 10L

data class CredentialRequest(
    val authorization: String?,
    val body: String,
)

data class UpstreamRequest(
    val path: String,
    val userIds: List<String>,
    val authorization: String?,
    val cookie: String?,
    val contentType: String?,
    val connection: String?,
    val hop: String?,
    val body: String,
)

class FakeTunnel(
    private val socket: DefaultWebSocketServerSession,
    val authorization: String?,
    val instanceName: String?,
    val query: String,
) {
    val received = Channel<JsonObject>(Channel.UNLIMITED)

    suspend fun next(type: String): JsonObject {
        while (true) {
            val message = received.receive()
            if (message.string("type") == type) return message
        }
    }

    suspend fun send(text: String) = socket.send(Frame.Text(text))

    suspend fun close(code: Short) = socket.close(CloseReason(code, "test"))
}

/** One loopback server standing in for both the gateway and the local inference server. */
class FakeGateway : AutoCloseable {
    val credentialRequests = CopyOnWriteArrayList<CredentialRequest>()
    val upstreamRequests = CopyOnWriteArrayList<UpstreamRequest>()
    private val tunnels = Channel<FakeTunnel>(Channel.UNLIMITED)

    @Volatile var credentialStatus = HttpStatusCode.OK.value

    @Volatile var sessionLifetimeMillis = HOUR_MILLIS

    @Volatile var healthAvailable = true

    private val server =
        embeddedServer(Netty, port = 0, host = "127.0.0.1") {
            install(WebSockets)
            routing {
                post("/join/credentials") {
                    credentialRequests +=
                        CredentialRequest(call.request.headers[HttpHeaders.Authorization], call.receiveText())
                    val expires = System.currentTimeMillis() + sessionLifetimeMillis
                    call.respondText(
                        """{"token":"ejs_session${credentialRequests.size}","expires_at":$expires,""" +
                            """"instance_id":"test-instance"}""",
                        ContentType.Application.Json,
                        HttpStatusCode.fromValue(credentialStatus),
                    )
                }
                webSocket("/join") {
                    val tunnel =
                        FakeTunnel(
                            this,
                            call.request.headers[HttpHeaders.Authorization],
                            call.request.headers["X-Instance-Name"],
                            call.request.local.uri
                                .substringAfter('?'),
                        )
                    tunnels.send(tunnel)
                    for (frame in incoming) {
                        if (frame is Frame.Text) {
                            tunnel.received.send(protocolJson.parseToJsonElement(frame.readText()).jsonObject)
                        }
                    }
                }
                get("/health") {
                    if (healthAvailable) {
                        call.respondText(
                            """{"mode":"triton","serverReady":true,"modelName":"chat-model","modelReady":true}""",
                        )
                    } else {
                        call.respondText("", status = HttpStatusCode.NotFound)
                    }
                }
                get("/v1/models") {
                    call.respondText(
                        """{"object":"list","data":[{"id":"chat-model","capability":"chat"},""" +
                            """{"id":"embed-model","capability":"embed"},{"id":"raw","capability":"snapshot"},""" +
                            """{"id":"echo","owned_by":"k-infer","capability":"chat"}]}""",
                    )
                }
                get("/v1/redirect") {
                    call.respondRedirect("http://evil.example.test/stolen")
                }
                get("/v1/hop") {
                    call.response.header(HttpHeaders.Connection, "x-hop")
                    call.response.header("x-hop", "local-only")
                    call.response.header("x-ok", "keep")
                    call.respondText("hop")
                }
                post("/{path...}") {
                    val headers = call.request.headers
                    upstreamRequests +=
                        UpstreamRequest(
                            call.request.local.uri,
                            headers.getAll("x-user-id").orEmpty(),
                            headers[HttpHeaders.Authorization],
                            headers[HttpHeaders.Cookie],
                            headers[HttpHeaders.ContentType],
                            headers[HttpHeaders.Connection],
                            headers["x-hop"],
                            call.receiveText(),
                        )
                    call.response.header(HttpHeaders.SetCookie, "a=b")
                    call.response.header(HttpHeaders.Connection, "x-hop")
                    call.response.header("x-hop", "local-only")
                    call.respondTextWriter(ContentType.Text.EventStream) {
                        write("data: one\n\n")
                        flush()
                        write("data: [DONE]\n\n")
                    }
                }
            }
        }.start()

    private val port =
        runBlocking {
            server.engine
                .resolvedConnectors()
                .first()
                .port
        }

    fun client(userId: String? = null): GatewayJoinClient =
        GatewayJoinClient(
            JoinOptions(
                gatewayUrl = "ws://127.0.0.1:$port",
                token = "ejt_test",
                localBase = "http://127.0.0.1:$port",
                upstreamUserId = userId,
                name = "test",
                instanceId = "test-instance",
                instanceIdFile = Files.createTempDirectory("join").resolve("id"),
            ),
            JoinTimings(initialBackoff = POLL_MILLIS.milliseconds, maxBackoff = POLL_MILLIS.milliseconds),
        )

    suspend fun nextTunnel(): FakeTunnel = tunnels.receive()

    suspend fun awaitCredentialRequests(count: Int) {
        while (credentialRequests.size < count) delay(POLL_MILLIS)
    }

    override fun close() = server.stop(0, 0)
}

private const val GATEWAY_TEST_TIMEOUT_MILLIS = 30_000L

internal fun withGateway(block: suspend kotlinx.coroutines.CoroutineScope.(FakeGateway) -> Unit) {
    FakeGateway().use { gateway ->
        kotlinx.coroutines.runBlocking { kotlinx.coroutines.withTimeout(GATEWAY_TEST_TIMEOUT_MILLIS) { block(gateway) } }
    }
}
