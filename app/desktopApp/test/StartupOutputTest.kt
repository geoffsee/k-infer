package org.gsio.kkt

import java.io.ByteArrayInputStream
import java.io.InputStream
import java.io.OutputStream
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

private const val TRACE =
    "Exception in thread \"main\" java.lang.reflect.InvocationTargetException\n" +
        "\tat org.example.Launcher.main(Launcher.java:1)\n" +
        "Caused by: java.lang.IllegalArgumentException: Model store config uses the removed 'profile' key.\n" +
        "\tat org.example.Store.load(Store.java:2)\n" +
        "\t... 5 more\n"

private class ExitedProcess(
    private val output: String,
) : Process() {
    override fun getOutputStream(): OutputStream = OutputStream.nullOutputStream()

    override fun getInputStream(): InputStream = ByteArrayInputStream(output.toByteArray())

    override fun getErrorStream(): InputStream = InputStream.nullInputStream()

    override fun waitFor() = 1

    override fun exitValue() = 1

    override fun isAlive() = false

    override fun destroy() = Unit
}

class StartupOutputTest {
    private fun checkout(): Path {
        val root = Files.createTempDirectory("k-infer-root")
        root.resolve("project.yaml").writeText("modules: []\n")
        root.resolve("kotlin").writeText("#!/bin/sh\n")
        return root
    }

    @Test
    fun earlyExitReportsTheServersOwnReason() {
        val bootstrap =
            ServerBootstrap(
                "http://127.0.0.1:1",
                rootFinder = { checkout() },
                startProcess = { ExitedProcess(TRACE) },
                pause = {},
                bundle = null,
            )
        val failure = assertFailsWith<IllegalStateException> { bootstrap.ensureRunning() }
        val message = failure.message.orEmpty()
        assertContains(message, "(exit=1)\nIllegalArgumentException: Model store config uses the removed 'profile' key.")
        assertFalse("Launcher.java" in message)
        assertEquals(message, ConnectionHints.forThrowable(failure).first)
    }

    @Test
    fun redactsAddressesAndSecrets() {
        val output = StartupOutput(mapOf("OPENAI_API_KEY" to "plain-value-123", "HOME" to "/home/someone"))
        output.add("error wss://gw.example.test/join 192.0.2.7:9000 ejt_abc Bearer xyz api_key=zzz plain-value-123 /home/someone")
        assertEquals(
            "error <url> <address> <redacted> Bearer <redacted> api_key=<redacted> <redacted> /home/someone",
            output.summary(),
        )
    }

    @Test
    fun keepsOnlyACappedTail() {
        val output = StartupOutput(emptyMap())
        assertEquals("", output.summary())
        repeat(500) { output.add("line $it " + "x".repeat(1_000)) }
        val summary = output.summary()
        assertTrue(summary.length <= 800)
        assertTrue(summary.startsWith("line 495 "))
    }
}
