package org.gsio.kkt.server

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class GatewayJoinTest {
    @Test
    fun defaultsLocalBaseToThisServer() {
        val options = embeddedJoinOptions(9999, mapOf("JOIN_TOKEN" to "ejt_test", "LOCAL_BASE" to ""))

        assertEquals("http://127.0.0.1:9999", options?.localBase)
    }

    @Test
    fun canBeSwitchedOff() {
        assertNull(embeddedJoinOptions(8080, mapOf("JOIN_TOKEN" to "ejt_test", "GATEWAY_JOIN" to "off")))
    }
}
