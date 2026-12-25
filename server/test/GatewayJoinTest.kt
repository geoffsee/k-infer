package org.gsio.kkt.server

import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class GatewayJoinTest {
    @Test
    fun defaultsLocalBaseToThisServer() {
        val emptyConfig = Files.createTempDirectory("gateway-join-test")
        val options =
            embeddedJoinOptions(
                9999,
                mapOf("JOIN_TOKEN" to "ejt_test", "LOCAL_BASE" to ""),
                workingDirectory = emptyConfig,
            )

        assertEquals("http://127.0.0.1:9999", options?.localBase)
    }

    @Test
    fun ignoresDeveloperDotEnvWhenIsolated() {
        val project = Files.createTempDirectory("gateway-join-project")
        Files.writeString(project.resolve("project.yaml"), "")
        Files.writeString(project.resolve(".env.join"), "JOIN_TOKEN=ejt_file\nLOCAL_BASE=http://127.0.0.1:9000\n")
        val emptyConfig = Files.createTempDirectory("gateway-join-isolated")

        val options =
            embeddedJoinOptions(
                9999,
                mapOf("JOIN_TOKEN" to "ejt_test", "LOCAL_BASE" to ""),
                workingDirectory = emptyConfig,
            )

        assertEquals("http://127.0.0.1:9999", options?.localBase)
    }

    @Test
    fun canBeSwitchedOff() {
        assertNull(embeddedJoinOptions(8080, mapOf("JOIN_TOKEN" to "ejt_test", "GATEWAY_JOIN" to "off")))
    }
}
