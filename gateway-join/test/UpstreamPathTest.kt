package org.gsio.kkt.join

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class UpstreamPathTest {
    @Test
    fun rewritesLegacyPrefixOnlyInProxyMode() {
        assertEquals("/v1/chat/completions", rewriteUpstreamPath("/ai/v1/chat/completions", proxyMode = true))
        assertEquals("/ai/v1/models", rewriteUpstreamPath("ai/v1/models", proxyMode = false))
    }

    @Test
    fun staysOnTheLocalOrigin() {
        assertEquals("http://127.0.0.1:8080/v1/models?a=%20b", resolveLocalTarget("127.0.0.1:8080/ignored", "/v1/models?a=%20b"))
        assertFailsWith<IllegalArgumentException> { resolveLocalTarget("http://127.0.0.1:8080", "//evil.example/x") }
        assertFailsWith<IllegalArgumentException> { resolveLocalTarget("http://127.0.0.1:8080", "v1") }
    }

    @Test
    fun buildsGatewayUrls() {
        assertEquals("https://gw.example.test", httpGatewayBase("wss://gw.example.test/"))
        assertEquals("https://gw.example.test", httpGatewayBase("wss://gw.example.test/join"))
        assertEquals("https://gw.example.test", httpGatewayBase("wss://gw.example.test/join/"))
        assertEquals("http://127.0.0.1:8787/prefix", httpGatewayBase("ws://127.0.0.1:8787/prefix/join"))
        assertEquals(
            "wss://gw.example.test/join?instance_id=id-1&name=a+b",
            joinUrl("https://gw.example.test", "id-1", "a b"),
        )
        assertEquals("ws://127.0.0.1:8787/prefix/join?instance_id=i", joinUrl("ws://127.0.0.1:8787/prefix/join/", "i", null))
    }

    @Test
    fun stripsConnectionNominatedHeaders() {
        val nominated =
            connectionNominatedHeaders(
                listOf(
                    "Connection" to "x-hop, Upgrade",
                    "x-hop" to "local-only",
                    "x-ok" to "keep",
                ),
            )
        assertTrue("x-hop" in nominated && "upgrade" in nominated && "connection" in nominated)
        assertFalse("x-ok" in nominated)
    }
}
