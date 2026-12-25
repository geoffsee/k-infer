package org.gsio.kkt.server

import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.install
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.ktor.server.routing.routing
import io.ktor.server.testing.ApplicationTestBuilder
import io.ktor.server.testing.testApplication
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.Json
import org.gsio.kkt.LOCAL_CONTROL_HEADER
import org.gsio.kkt.join.GatewayJoinSnapshot
import org.gsio.kkt.join.GatewayJoinState
import org.gsio.kkt.join.JoinOptions
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

private class FakeSessions {
    val started = mutableListOf<CompletableDeferred<Unit>>()
    val statuses = mutableListOf<MutableStateFlow<GatewayJoinSnapshot>>()

    fun create(): GatewayJoinSession {
        val running = CompletableDeferred<Unit>()
        val status = MutableStateFlow(GatewayJoinSnapshot())
        started += running
        statuses += status
        return GatewayJoinSession(status) {
            running.complete(Unit)
            awaitCancellation()
        }
    }

    fun awaitRun(index: Int) = runBlocking { withTimeout(TIMEOUT_MILLIS) { started[index].await() } }

    private companion object {
        const val TIMEOUT_MILLIS = 5_000L
    }
}

private val options = JoinOptions(gatewayUrl = "wss://secret-gateway.example.test", token = "ejt_secret", name = "desk")

private fun controller(sessions: FakeSessions) = GatewayJoinController(options, CoroutineScope(Dispatchers.Default)) { sessions.create() }

class GatewayRoutesTest {
    @Test
    fun controllerPausesResumesAndReconnects() {
        val sessions = FakeSessions()
        val gateway = controller(sessions)
        assertEquals("STOPPED", gateway.snapshot().state)
        gateway.start()
        gateway.start()
        sessions.awaitRun(0)
        assertEquals("CONNECTING", gateway.snapshot().state)
        sessions.statuses[0].value = GatewayJoinSnapshot(GatewayJoinState.CONNECTED, "desk", 0, 7L)
        assertEquals("CONNECTED", gateway.snapshot().state)
        gateway.pause()
        assertEquals("STOPPED", gateway.snapshot().state)
        assertEquals(7L, gateway.snapshot().lastConnectedAtMs)
        gateway.start()
        assertEquals(1, sessions.started.size)
        gateway.resume()
        sessions.awaitRun(1)
        gateway.reconnect()
        sessions.awaitRun(2)
        assertEquals(7L, gateway.snapshot().lastConnectedAtMs)
        sessions.statuses[2].value = GatewayJoinSnapshot(GatewayJoinState.FATAL, lastError = "fatal_close_4001")
        assertEquals("FATAL", gateway.snapshot().state)
        gateway.shutdown()
    }

    private fun ApplicationTestBuilder.gatewayApp(
        gateway: GatewayJoinController,
        local: Boolean = true,
    ) = application {
        install(ContentNegotiation) { json(Json { encodeDefaults = true }) }
        routing { installGatewayRoutes(gateway) { local } }
    }

    private suspend fun ApplicationTestBuilder.control(
        action: String,
        marked: Boolean = true,
        origin: String? = null,
    ): HttpResponse =
        client.post("/gateway/control") {
            contentType(ContentType.Application.Json)
            if (marked) header(LOCAL_CONTROL_HEADER, "1")
            origin?.let { header(HttpHeaders.Origin, it) }
            setBody("""{"action":"$action"}""")
        }

    @Test
    fun statusNeverExposesAddressOrToken() =
        testApplication {
            gatewayApp(controller(FakeSessions()))
            val body = client.get("/gateway/status").bodyAsText()
            assertContains(body, "\"instanceName\":\"desk\"")
            assertFalse("secret" in body)
        }

    @Test
    fun controlWorksForLocalCallersOnly() =
        testApplication {
            val sessions = FakeSessions()
            gatewayApp(controller(sessions))
            assertEquals(HttpStatusCode.OK, control("resume").status)
            assertEquals(HttpStatusCode.OK, control("reconnect").status)
            val paused = control("pause")
            assertTrue("\"state\":\"STOPPED\"" in paused.bodyAsText())
            assertEquals(HttpStatusCode.BadRequest, control("explode").status)
            assertEquals(HttpStatusCode.Forbidden, control("resume", marked = false).status)
            assertEquals(HttpStatusCode.Forbidden, control("resume", origin = "http://site.example.test").status)
        }

    @Test
    fun remoteCallersAreRefused() =
        testApplication {
            gatewayApp(controller(FakeSessions()), local = false)
            assertEquals(HttpStatusCode.Forbidden, control("pause").status)
        }

    @Test
    fun unconfiguredGatewayIsReportedClearly() =
        testApplication {
            gatewayApp(GatewayJoinController(options = null))
            assertContains(client.get("/gateway/status").bodyAsText(), "\"state\":\"DISABLED\"")
            val refused = control("pause")
            assertEquals(HttpStatusCode.Conflict, refused.status)
            assertContains(refused.bodyAsText(), "not configured")
        }

    @Test
    fun recognisesLoopbackAddresses() {
        assertTrue(isLoopbackAddress("127.0.0.1"))
        assertTrue(isLoopbackAddress("0:0:0:0:0:0:0:1"))
        assertFalse(isLoopbackAddress("192.0.2.10"))
    }
}
