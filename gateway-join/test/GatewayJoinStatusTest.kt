package org.gsio.kkt.join

import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import java.io.IOException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class GatewayJoinStatusTest {
    @Test
    fun trackerMovesThroughTheLifecycle() {
        val tracker = JoinStatusTracker("desk", clock = { 42L })
        assertEquals(GatewayJoinState.STOPPED, tracker.status.value.state)
        tracker.connecting()
        assertEquals(GatewayJoinState.CONNECTING, tracker.status.value.state)
        tracker.connected()
        assertEquals(GatewayJoinSnapshot(GatewayJoinState.CONNECTED, "desk", 0, 42L, null), tracker.status.value)
        tracker.closed(4401)
        tracker.retrying(null)
        assertEquals("connection_closed_4401", tracker.status.value.lastError)
        tracker.connecting()
        assertEquals(GatewayJoinState.RECONNECTING, tracker.status.value.state)
        tracker.retrying(IOException("wss://secret.example.test ejt_secret"))
        assertEquals(2, tracker.status.value.reconnectAttempts)
        assertEquals("connection_failed", tracker.status.value.lastError)
        tracker.stopped()
        assertEquals(GatewayJoinState.STOPPED, tracker.status.value.state)
        assertEquals(42L, tracker.status.value.lastConnectedAtMs)
        tracker.fatal(FatalCloseException(4001))
        tracker.stopped()
        assertEquals(GatewayJoinState.FATAL, tracker.status.value.state)
        assertEquals("fatal_close_4001", tracker.status.value.lastError)
    }

    @Test
    fun categorisesFailuresWithoutTheirMessages() {
        assertEquals("credentials_rejected", errorCategory(CredentialsException("secret", 401)))
        assertEquals("credentials_failed", errorCategory(CredentialsException("secret", 500)))
        assertEquals("handshake_timeout", errorCategory(HandshakeTimeoutException()))
        assertEquals("invalid_config", errorCategory(IllegalArgumentException("secret")))
    }

    @Test
    fun clientReportsConnectedThenStopped() =
        withGateway { gateway ->
            val client = gateway.client()
            val job = launch { client.run() }
            gateway.nextTunnel()
            val connected = client.status.first { it.state == GatewayJoinState.CONNECTED }
            assertEquals("test", connected.instanceName)
            assertNotNull(connected.lastConnectedAtMs)
            assertNull(connected.lastError)
            job.cancelAndJoin()
            assertEquals(GatewayJoinState.STOPPED, client.status.value.state)
        }

    @Test
    fun invalidOptionsAreFatal() =
        withGateway {
            val client = GatewayJoinClient(JoinOptions(gatewayUrl = "ws://127.0.0.1:1", token = "not-a-bootstrap-token"))
            assertFailsWith<IllegalArgumentException> { client.run() }
            assertEquals(GatewayJoinState.FATAL, client.status.value.state)
            assertEquals("invalid_config", client.status.value.lastError)
        }

    @Test
    fun tunnelNeverForwardsTheLocalControlHeader() {
        assertTrue("x-k-infer-local-control" in droppedRequestHeaders)
    }
}
