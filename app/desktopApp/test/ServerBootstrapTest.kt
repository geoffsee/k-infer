package org.gsio.kkt

import com.sun.net.httpserver.HttpServer
import java.io.ByteArrayInputStream
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.io.path.createDirectories
import kotlin.io.path.writeText
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ServerBootstrapTest {
    private val servers = mutableListOf<HttpServer>()

    @AfterTest
    fun stopServers() = servers.forEach { it.stop(0) }

    private fun healthServer(statuses: (Int) -> Int): String {
        val calls = AtomicInteger()
        val server = HttpServer.create(InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0)
        server.createContext("/health") { exchange ->
            exchange.sendResponseHeaders(statuses(calls.getAndIncrement()), -1)
            exchange.close()
        }
        server.start()
        servers += server
        return "http://127.0.0.1:${server.address.port}"
    }

    private fun projectRoot(): Path {
        val root = Files.createTempDirectory("k-infer-root")
        root.resolve("project.yaml").writeText("modules: []\n")
        root.resolve("kotlin").writeText("#!/bin/sh\n")
        return root
    }

    @Test
    fun reusesHealthyServerWithoutStartingProcess() {
        val statuses = mutableListOf<String>()
        val bootstrap =
            ServerBootstrap(healthServer { 200 }, startProcess = { error("must not start") })
        bootstrap.ensureRunning { statuses += it }
        bootstrap.close()
        assertEquals("Chat server already running.", statuses.last())
    }

    @Test
    fun reportsMissingRootAndWrapper() {
        val baseUrl = healthServer { 503 }
        assertFailsWith<IllegalStateException> { ServerBootstrap(baseUrl, rootFinder = { null }).ensureRunning() }
        val root = Files.createTempDirectory("k-infer-empty")
        assertFailsWith<IllegalArgumentException> { ServerBootstrap(baseUrl, rootFinder = { root }).ensureRunning() }
    }

    @Test
    fun startsChildWithSecretsAndStopsItOnClose() {
        val root = projectRoot()
        root.resolve(".env.secrets").writeText("K_INFER_BACKEND=echo\n")
        val process = FakeProcess(alive = true)
        var builder: ProcessBuilder? = null
        val statuses = mutableListOf<String>()
        val bootstrap =
            ServerBootstrap(
                healthServer { if (it < 2) 503 else 200 },
                rootFinder = { root },
                startProcess = {
                    builder = it
                    process
                },
                pause = {},
            )
        bootstrap.ensureRunning { statuses += it }
        assertEquals(listOf(root.resolve("kotlin").toAbsolutePath().toString(), "run", "-m", "server"), builder!!.command())
        assertEquals("echo", builder!!.environment()["K_INFER_BACKEND"])
        assertTrue("Waiting for server health…" in statuses)
        assertEquals("Chat server is up.", statuses.last())
        bootstrap.close()
        assertTrue(process.destroyed)
        assertTrue(process.forced)
        bootstrap.close()
    }

    @Test
    fun failsWhenChildExitsOrNeverBecomesHealthy() {
        val baseUrl = healthServer { 503 }
        val root = projectRoot()
        val exited = ServerBootstrap(baseUrl, rootFinder = { root }, startProcess = { FakeProcess(alive = false) })
        assertTrue(assertFailsWith<IllegalStateException> { exited.ensureRunning() }.message!!.contains("exit=3"))
        val slow = FakeProcess(alive = true, exitsOnDestroy = true)
        val timedOut =
            ServerBootstrap(baseUrl, readyTimeout = Duration.ZERO, rootFinder = { root }, startProcess = { slow })
        assertTrue(assertFailsWith<IllegalStateException> { timedOut.ensureRunning() }.message!!.contains("Timed out"))
        assertTrue(slow.forced)
        timedOut.close()
        assertTrue(slow.destroyed)
    }

    @Test
    fun locatesProjectRootFromStartOrHome() {
        val root = projectRoot()
        val nested = root.resolve("a/b").createDirectories()
        assertEquals(root.toRealPath(), ServerBootstrap.findProjectRoot(nested, home = null)?.toRealPath())
        assertEquals(root.toRealPath(), ServerBootstrap.findProjectRoot(Path.of("/"), home = root.toString())?.toRealPath())
        val bare = Files.createTempDirectory("k-infer-bare")
        bare.resolve("project.yaml").writeText("")
        assertNull(ServerBootstrap.findProjectRoot(bare, home = " ")?.takeIf { it.startsWith(bare) })
        val windows = Files.createTempDirectory("k-infer-win")
        windows.resolve("project.yaml").writeText("")
        windows.resolve("kotlin.bat").writeText("")
        assertEquals(windows.toRealPath(), ServerBootstrap.findProjectRoot(windows, home = null)?.toRealPath())
    }

    @Test
    fun parsesDotEnvWithoutOverridingEnvironment() {
        val file = Files.createTempFile("k-infer", ".env")
        file.writeText(
            "# comment\n\nnoequals\n=missing\nA = \"one\"\nB='two'\nC=three\nD=\"open\nE='\nKEEP=new\n",
        )
        val env = mutableMapOf("KEEP" to "old")
        ServerBootstrap.loadDotEnv(file, env)
        ServerBootstrap.loadDotEnv(file.resolveSibling("missing-${System.nanoTime()}"), env)
        assertEquals(
            mapOf("KEEP" to "old", "A" to "one", "B" to "two", "C" to "three", "D" to "\"open", "E" to "'"),
            env,
        )
        assertFalse("" in env)
    }
}

private class FakeProcess(
    @Volatile private var alive: Boolean,
    private val exitsOnDestroy: Boolean = false,
) : Process() {
    var destroyed = false
    var forced = false

    override fun getOutputStream(): OutputStream = OutputStream.nullOutputStream()

    override fun getInputStream(): InputStream = ByteArrayInputStream("ready\n".toByteArray())

    override fun getErrorStream(): InputStream = InputStream.nullInputStream()

    override fun waitFor(): Int = exitValue()

    override fun waitFor(
        timeout: Long,
        unit: TimeUnit,
    ): Boolean = !alive

    override fun exitValue(): Int = 3

    override fun isAlive(): Boolean = alive

    override fun destroy() {
        destroyed = true
        if (exitsOnDestroy) alive = false
    }

    override fun destroyForcibly(): Process {
        forced = true
        return this
    }
}
