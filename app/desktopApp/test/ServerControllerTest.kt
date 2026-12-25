package org.gsio.kkt

import com.sun.net.httpserver.HttpServer
import java.net.InetAddress
import java.net.InetSocketAddress
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.io.path.createDirectories
import kotlin.io.path.writeText
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ServerControllerTest {
    private val healthy = AtomicBoolean()
    private val http =
        HttpServer.create(InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0).apply {
            createContext("/health") { exchange ->
                exchange.sendResponseHeaders(if (healthy.get()) 200 else 503, -1)
                exchange.close()
            }
            start()
        }
    private val baseUrl = "http://127.0.0.1:${http.address.port}"

    @AfterTest
    fun stopHttp() = http.stop(0)

    private fun checkout(): Path {
        val root = Files.createTempDirectory("k-infer-root")
        root.resolve("project.yaml").writeText("modules: []\n")
        root.resolve("kotlin").writeText("#!/bin/sh\n")
        return root
    }

    // A real child, so that stop and restart are exercised against the operating system.
    private val children = mutableListOf<Process>()

    private fun bootstrap() =
        ServerBootstrap(
            baseUrl,
            rootFinder = { checkout() },
            startProcess = { ProcessBuilder("sleep", "60").start().also { children += it } },
            pause = { healthy.set(true) },
            bundle = null,
        )

    @Test
    fun startsStopsAndRestartsOnlyItsOwnChild() {
        val bootstrap = bootstrap()
        val controller = ServerController(bootstrap)
        controller.ensureRunning()
        assertTrue(bootstrap.isOwned && bootstrap.isRunning)
        healthy.set(false)
        controller.stop()
        assertFalse(children.single().isAlive)
        assertEquals(ProcessView(stoppedByUser = true), controller.view())
        assertFalse(bootstrap.isRunning)
        controller.restart()
        assertEquals(2, children.size)
        assertEquals(ProcessView(owned = true), controller.view())
        children.last().destroy()
        children.last().waitFor()
        assertTrue(controller.view().failed)
        controller.close()
        healthy.set(false)
        assertFailsWith<IllegalStateException> { controller.ensureRunning() }
        assertEquals(2, children.size)
    }

    @Test
    fun attachedServerSurvivesStop() {
        healthy.set(true)
        val bootstrap = bootstrap()
        bootstrap.start()
        assertFalse(bootstrap.isOwned)
        bootstrap.stop()
        assertTrue(bootstrap.isRunning)
        assertTrue(children.isEmpty())
    }

    @Test
    fun bundledJarRunsWithTheBundledRuntime() {
        val contents = Files.createTempDirectory("k-infer-app")
        contents
            .resolve("server")
            .createDirectories()
            .resolve("k-infer-server.jar")
            .writeText("")
        val data = contents.resolve("data")
        val bundle =
            assertNotNull(
                BundledServer.find(
                    appPath = contents.resolve("MacOS/k-infer").toString(),
                    jarOverride = null,
                    home = data.toString(),
                    userHome = contents.toString(),
                ),
            )
        var command = emptyList<String>()
        val bootstrap =
            ServerBootstrap(
                baseUrl,
                startProcess = {
                    command = it.command()
                    ProcessBuilder("sleep", "60").start()
                },
                pause = { healthy.set(true) },
                bundle = bundle,
            )
        bootstrap.start()
        bootstrap.close()
        assertEquals(listOf(bundle.java.toString(), "-jar", bundle.jar.toString()), command)
        assertTrue(Files.isDirectory(data))
        assertNull(BundledServer.find(appPath = null, jarOverride = " ", home = null, userHome = "/"))
    }
}
