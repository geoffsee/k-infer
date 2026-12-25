package org.gsio.kkt

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import java.net.InetAddress
import java.net.InetSocketAddress
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

private class FakeProbe : ServiceProbe {
    var health: ServerHealthResponse? = null
    var gateway: GatewayStatusResponse? = null

    override suspend fun health() = health

    override suspend fun gateway() = gateway

    override suspend fun control(action: String) = true
}

private val ready = ServerHealthResponse(mode = "echo", modelName = "tiny", modelReady = true)

class ServiceStatusTest {
    private val probe = FakeProbe()
    private var process = ProcessView()
    private val events = mutableListOf<ServiceEvent>()
    private var now = 0L
    private val poller =
        ServiceStatusPoller(
            probe,
            "http://localhost:8080",
            remote = false,
            process = { process },
            events = ServiceEventDetector(clock = { now }),
            onEvent = { events += it },
        )

    private fun poll() = runBlocking { poller.pollOnce() }

    @Test
    fun followsAnOwnedServerThroughItsLife() {
        process = ProcessView(starting = true, owned = true)
        poll()
        assertEquals(ServerState.STARTING, poller.snapshot.value.server)
        probe.health = ServerHealthResponse(mode = "triton", modelLoad = ModelLoadProgress("loading", percent = 10, modelName = "tiny"))
        process = ProcessView(owned = true)
        poll()
        assertEquals(Ownership.OWNED, poller.snapshot.value.ownership)
        assertTrue(poller.snapshot.value.modelLoading)
        assertEquals("tiny", poller.snapshot.value.modelName)
        probe.health = ready
        poll()
        poll()
        assertEquals(listOf(ServiceEvent.SERVER_READY, ServiceEvent.MODEL_READY), events)
        probe.health = ServerHealthResponse(mode = "triton", modelLoad = ModelLoadProgress("failed"))
        poll()
        assertEquals(ServiceEvent.MODEL_FAILED, events.last())
    }

    @Test
    fun toleratesOneMissedPollThenBacksOff() {
        probe.health = ready
        poll()
        assertEquals(3_000L, poller.nextDelayMs())
        probe.health = null
        poll()
        assertEquals(ServerState.RUNNING, poller.snapshot.value.server)
        poll()
        assertEquals(ServerState.STOPPED, poller.snapshot.value.server)
        assertEquals(ServiceEvent.SERVER_STOPPED, events.last())
        assertEquals(12_000L, poller.nextDelayMs())
        repeat(3) { poll() }
        assertEquals(15_000L, poller.nextDelayMs())
    }

    @Test
    fun userStopIsImmediateAndSilent() {
        probe.health = ready
        poll()
        events.clear()
        probe.health = null
        process = ProcessView(stoppedByUser = true)
        poll()
        assertEquals(ServerState.STOPPED, poller.snapshot.value.server)
        assertEquals(emptyList(), events)
    }

    @Test
    fun crashIsReportedOnce() {
        process = ProcessView(owned = true, failed = true)
        poll()
        poll()
        assertEquals(ServerState.FAILED, poller.snapshot.value.server)
        assertEquals(listOf(ServiceEvent.SERVER_FAILED), events)
    }

    @Test
    fun gatewayEventsAreEdgeTriggeredAndRateLimited() {
        probe.health = ready
        probe.gateway = gatewayStatus("CONNECTING")
        poll()
        events.clear()

        fun gatewayBecomes(state: String) {
            probe.gateway = gatewayStatus(state)
            poll()
        }
        gatewayBecomes("CONNECTED")
        gatewayBecomes("CONNECTED")
        gatewayBecomes("RECONNECTING")
        gatewayBecomes("CONNECTED")
        assertEquals(listOf(ServiceEvent.GATEWAY_CONNECTED, ServiceEvent.GATEWAY_DISCONNECTED), events)
        now += 60_000
        gatewayBecomes("STOPPED")
        gatewayBecomes("CONNECTED")
        gatewayBecomes("FATAL")
        assertEquals(listOf(ServiceEvent.GATEWAY_CONNECTED, ServiceEvent.GATEWAY_FATAL), events.drop(2))
    }

    @Test
    fun remoteSnapshotsStayRemoteAndBuildTheApiUrl() {
        val remote = ServiceStatusPoller(probe, "http://box.example.test/v1/", remote = true)
        runBlocking { remote.pollOnce() }
        assertEquals(Ownership.REMOTE, remote.snapshot.value.ownership)
        assertEquals("http://box.example.test/v1", remote.snapshot.value.apiBaseUrl)
    }

    @Test
    fun runPollsAgainWhenRefreshed() =
        runBlocking {
            val job = launch { poller.run() }
            withTimeout(5_000) { poller.snapshot.first { it.server == ServerState.STOPPED } }
            probe.health = ready
            poller.refresh()
            withTimeout(2_000) { poller.snapshot.first { it.server == ServerState.RUNNING } }
            job.cancel()
        }

    @Test
    fun httpProbeReadsHealthStatusAndControl() {
        val server = HttpServer.create(InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0)
        val controls = mutableListOf<Pair<String, String?>>()

        fun route(
            path: String,
            body: String,
        ) = server.createContext(path) { exchange ->
            if (path == "/gateway/control") {
                controls += exchange.requestBody.reader().readText() to exchange.requestHeaders.getFirst(LOCAL_CONTROL_HEADER)
            }
            val bytes = body.toByteArray()
            exchange.sendResponseHeaders(200, bytes.size.toLong())
            exchange.responseBody.use { it.write(bytes) }
        }
        route("/health", """{"mode":"echo","somethingNew":1}""")
        route("/gateway/status", "not json")
        route("/gateway/control", "{}")
        server.start()
        val probe = HttpServiceProbe("http://127.0.0.1:${server.address.port}/v1")
        runBlocking {
            assertEquals("echo", probe.health()?.mode)
            assertNull(probe.gateway())
            assertTrue(probe.control("pause"))
            server.stop(0)
            assertNull(probe.health())
            assertFalse(probe.control("pause"))
        }
        assertEquals("""{"action":"pause"}""" to "1", controls.single())
    }
}
