package org.gsio.kkt.join

import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.IOException
import java.util.Base64
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds

class GatewayJoinClientTest {
    @Test
    fun exchangesTokenSaysHelloAndReports() =
        withGateway { gateway ->
            val job = launch { gateway.client().run() }
            val tunnel = gateway.nextTunnel()

            assertEquals("Bearer ejt_test", gateway.credentialRequests.single().authorization)
            assertEquals("""{"instance_id":"test-instance","name":"test"}""", gateway.credentialRequests.single().body)
            assertEquals("Bearer ejs_session1", tunnel.authorization)
            assertEquals("test", tunnel.instanceName)
            assertEquals("instance_id=test-instance&name=test", tunnel.query)
            val hello = tunnel.next("hello")
            assertEquals("1", hello.getValue("v").jsonPrimitive.content)
            val host = tunnel.next("host_report")
            assertEquals("ok", host.string("health"))
            assertEquals("""["chat-model"]""", host.getValue("loaded_models").toString())
            val models =
                tunnel
                    .next("models_report")
                    .getValue("models")
                    .jsonArray
                    .map { it.jsonObject }
            assertEquals(listOf("chat-model", "embed-model"), models.map { it.string("id") })
            assertEquals(listOf("chat", "embedding"), models.map { it.string("kind") })
            assertEquals(listOf("loaded", "available"), models.map { it.string("status") })
            job.cancelAndJoin()
        }

    @Test
    fun forwardsRequestsAndReturnsStreamedBodiesWhole() =
        withGateway { gateway ->
            val job = launch { gateway.client(userId = "quota-user").run() }
            val tunnel = gateway.nextTunnel()
            val body = Base64.getEncoder().encodeToString("""{"stream":true}""".toByteArray())

            tunnel.send(
                """{"v":1,"type":"http_request","id":"r1","method":"POST","path":"/ai/v1/chat/completions",""" +
                    """"headers":[["content-type","application/json"],["content-length","15"],["x-user-id","spoofed"],""" +
                    """["authorization","Bearer client"],["cookie","a=b"],["connection","x-hop"],["x-hop","local-only"]],""" +
                    """"bodyBase64":"$body"}""",
            )
            val response = tunnel.next("http_response")

            assertEquals("r1", response.string("id"))
            assertEquals("200", response.getValue("status").jsonPrimitive.content)
            val decoded = String(Base64.getDecoder().decode(response.string("bodyBase64")))
            assertEquals("data: one\n\ndata: [DONE]\n\n", decoded)
            val names = response.headerPairs("headers").map { it.first }
            assertTrue("content-type" in names)
            assertFalse("set-cookie" in names || "transfer-encoding" in names)
            assertFalse("connection" in names || "x-hop" in names)
            val upstream = gateway.upstreamRequests.single()
            assertEquals(listOf("quota-user"), upstream.userIds)
            assertEquals("""{"stream":true}""", upstream.body)
            assertEquals("application/json", upstream.contentType)
            assertNull(upstream.authorization)
            assertNull(upstream.cookie)
            assertNull(upstream.connection)
            assertNull(upstream.hop)
            job.cancelAndJoin()
        }

    @Test
    fun returnsRedirectsWithoutLeavingLocalBase() =
        withGateway { gateway ->
            val job = launch { gateway.client().run() }
            val tunnel = gateway.nextTunnel()

            tunnel.send("""{"v":1,"type":"http_request","id":"redir","method":"GET","path":"/v1/redirect","headers":[]}""")
            val response = tunnel.next("http_response")

            assertEquals("redir", response.string("id"))
            assertEquals("302", response.getValue("status").jsonPrimitive.content)
            val location =
                response
                    .headerPairs("headers")
                    .firstOrNull { it.first.equals("location", ignoreCase = true) }
                    ?.second
            assertEquals("http://evil.example.test/stolen", location)
            assertTrue(gateway.upstreamRequests.isEmpty())
            job.cancelAndJoin()
        }

    @Test
    fun stripsHopByHopResponseHeaders() =
        withGateway { gateway ->
            val job = launch { gateway.client().run() }
            val tunnel = gateway.nextTunnel()

            tunnel.send("""{"v":1,"type":"http_request","id":"hop","method":"GET","path":"/v1/hop","headers":[]}""")
            val response = tunnel.next("http_response")
            val names = response.headerPairs("headers").map { it.first.lowercase() }

            assertEquals("hop", response.string("id"))
            assertTrue("x-ok" in names)
            assertFalse("connection" in names || "x-hop" in names)
            job.cancelAndJoin()
        }

    @Test
    fun handshakeTimeoutIsRetryableIoException() =
        runBlocking {
            val failure =
                assertFailsWith<IOException> {
                    withConnectTimeout(40.milliseconds) {
                        delay(250)
                        "connected"
                    }
                }
            assertTrue("timed out" in failure.message.orEmpty())
        }

    @Test
    fun answersBadRequestsWithAnError() =
        withGateway { gateway ->
            val job = launch { gateway.client().run() }
            val tunnel = gateway.nextTunnel()

            tunnel.send("not json")
            tunnel.send("""{"v":1,"type":"http_request","id":"r2","path":"//evil.example/x"}""")
            val error = tunnel.next("error")

            assertEquals("r2", error.string("id"))
            assertEquals("invalid upstream path", error.string("message"))
            job.cancelAndJoin()
        }

    @Test
    fun reconnectsReusingTheSessionUnlessItExpired() =
        withGateway { gateway ->
            val job = launch { gateway.client().run() }

            gateway.nextTunnel().close(1000)
            val second = gateway.nextTunnel()
            assertEquals("Bearer ejs_session1", second.authorization)
            second.close(4401)

            assertEquals("Bearer ejs_session2", gateway.nextTunnel().authorization)
            job.cancelAndJoin()
        }

    @Test
    fun refreshesSessionsInsideTheExpirySkew() =
        withGateway { gateway ->
            gateway.sessionLifetimeMillis = SESSION_REFRESH_SKEW_MILLIS - 1
            val job = launch { gateway.client().run() }

            gateway.nextTunnel().close(1000)

            assertEquals("Bearer ejs_session2", gateway.nextTunnel().authorization)
            job.cancelAndJoin()
        }

    @Test
    fun stopsOnFatalCloseCodes() =
        withGateway { gateway ->
            val result = async { runCatching { gateway.client().run() } }
            gateway.nextTunnel().close(4001)

            assertTrue(result.await().exceptionOrNull() is FatalCloseException)
        }

    @Test
    fun stopsWhenTheBootstrapTokenIsRejected() =
        withGateway { gateway ->
            gateway.credentialStatus = 401

            val failure = assertFailsWith<CredentialsException> { gateway.client().run() }

            assertTrue(failure.bootstrapRejected)
            assertEquals(1, gateway.credentialRequests.size)
        }

    @Test
    fun retriesOtherCredentialFailures() =
        withGateway { gateway ->
            gateway.credentialStatus = 503
            val job = launch { gateway.client().run() }
            withTimeout(TIMEOUT_MILLIS) { gateway.awaitCredentialRequests(2) }

            gateway.credentialStatus = 200

            assertTrue(
                gateway
                    .nextTunnel()
                    .authorization
                    .orEmpty()
                    .startsWith("Bearer ejs_"),
            )
            job.cancelAndJoin()
        }

    @Test
    fun judgesAnUpstreamWithoutHealthByItsCatalog() =
        withGateway { gateway ->
            gateway.healthAvailable = false
            val job = launch { gateway.client(userId = "quota-user").run() }
            val tunnel = gateway.nextTunnel()

            val host = tunnel.next("host_report")
            val models =
                tunnel
                    .next("models_report")
                    .getValue("models")
                    .jsonArray
                    .map { it.jsonObject }

            assertEquals("ok", host.string("health"))
            assertEquals("[]", host.getValue("loaded_models").toString())
            assertEquals(listOf("loaded", "loaded"), models.map { it.string("status") })
            job.cancelAndJoin()
        }

    private fun withGateway(block: suspend kotlinx.coroutines.CoroutineScope.(FakeGateway) -> Unit) {
        FakeGateway().use { gateway -> runBlocking { withTimeout(TIMEOUT_MILLIS) { block(gateway) } } }
    }

    private companion object {
        const val TIMEOUT_MILLIS = 30_000L
    }
}
