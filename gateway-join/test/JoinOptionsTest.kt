package org.gsio.kkt.join

import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull

class JoinOptionsTest {
    private fun directory(): Path = Files.createTempDirectory("join-options")

    @Test
    fun normalizesLocalBase() {
        assertEquals("https://ai.example.test", normalizeLocalBase("https://ai.example.test/v1/"))
        assertEquals("https://ai.example.test", normalizeLocalBase("https://ai.example.test/V1"))
        assertEquals("http://127.0.0.1:8080", normalizeLocalBase(" http://127.0.0.1:8080/ "))
    }

    @Test
    fun unconfiguredWithoutToken() {
        assertNull(JoinOptions.fromEnv(emptyMap(), directory()))
    }

    @Test
    fun readsDotEnvFromProjectRootAndEnvironmentWins() {
        val root = directory()
        Files.writeString(root.resolve("project.yaml"), "")
        Files.writeString(
            root.resolve(".env.join"),
            "# comment\nexport JOIN_TOKEN='ejt_file'\nGATEWAY_URL=\"wss://file.example.test\"\nINSTANCE_NAME=file\n",
        )
        val nested = Files.createDirectories(root.resolve("a/b"))

        val options = assertNotNull(JoinOptions.fromEnv(mapOf("INSTANCE_NAME" to "env"), nested))

        assertEquals("ejt_file", options.token)
        assertEquals("wss://file.example.test", options.gatewayUrl)
        assertEquals("env", options.name)
        assertEquals("http://127.0.0.1:8080", options.localBase)
        assertEquals(1200, options.upstreamTimeoutSeconds)
        assertEquals(
            root.toRealPath().resolve(".edge-instance-id"),
            options.instanceIdFile.parent
                .toRealPath()
                .resolve(".edge-instance-id"),
        )
    }

    @Test
    fun readsAliasesAndOverrides() {
        val environment =
            mapOf(
                "EDGE_JOIN_TOKEN" to "ejt_env",
                "EDGE_GATEWAY_URL" to "wss://alias.example.test",
                "X_USER_ID" to " user ",
                "UPSTREAM_TIMEOUT_SECS" to "5",
                "LOCAL_BASE" to "http://upstream.example.test/v1",
                "INSTANCE_ID" to "fixed",
            )

        val options =
            assertNotNull(JoinOptions.fromEnv(environment, directory(), overrides = mapOf("JOIN_TOKEN" to "ejt_flag")))

        assertEquals("ejt_flag", options.token)
        assertEquals("wss://alias.example.test", options.gatewayUrl)
        assertEquals("user", options.upstreamUserId)
        assertEquals(5, options.upstreamTimeoutSeconds)
        assertEquals("http://upstream.example.test", options.localBase)
        assertEquals("fixed", options.instanceId)
    }

    @Test
    fun validatesTokenAndTimeoutWithoutLeakingThem() {
        assertFailsWith<IllegalArgumentException> { JoinOptions("ws://h", "ejs_wrong").validate() }
        assertFailsWith<IllegalArgumentException> { JoinOptions("ws://h", "ejt_x", upstreamTimeoutSeconds = 0).validate() }
        val text = JoinOptions("wss://private.example.test", "ejt_private").toString()
        assertFalse("private" in text)
    }

    @Test
    fun rejectsMalformedUpstreamTimeout() {
        assertEquals(1200, JoinOptions.parseUpstreamTimeout(null))
        assertEquals(5, JoinOptions.parseUpstreamTimeout("5"))
        assertFailsWith<IllegalArgumentException> { JoinOptions.parseUpstreamTimeout("60s") }
        assertFailsWith<IllegalArgumentException> { JoinOptions.parseUpstreamTimeout("0") }
        assertFailsWith<IllegalArgumentException> {
            JoinOptions.fromEnv(mapOf("JOIN_TOKEN" to "ejt_x", "UPSTREAM_TIMEOUT_SECS" to "60s"), directory())
        }
    }

    @Test
    fun persistsInstanceId() {
        val file = directory().resolve("nested/.edge-instance-id")
        val options = JoinOptions("ws://h", "ejt_x", instanceIdFile = file)

        val first = resolveInstanceId(options)

        assertEquals(first, Files.readString(file))
        assertEquals(first, resolveInstanceId(options))
        assertEquals("given", resolveInstanceId(options.copy(instanceId = "given")))
    }

    @Test
    fun parsesArguments() {
        assertEquals(
            mapOf("LOCAL_BASE" to "http://h", "INSTANCE_NAME" to "n"),
            parseArguments(listOf("--local", "http://h", "--name=n")),
        )
        assertFailsWith<IllegalArgumentException> { parseArguments(listOf("--local")) }
        val unknown = assertFailsWith<IllegalArgumentException> { parseArguments(listOf("--nope")) }
        assertFalse("--nope" in unknown.message.orEmpty())
        val missing =
            assertFailsWith<IllegalArgumentException> {
                parseArguments(listOf("--local", "--token", "ejt_secret_token"))
            }
        assertEquals("Missing value for --local", missing.message)
        assertFalse("ejt_secret_token" in missing.message.orEmpty())
    }
}
