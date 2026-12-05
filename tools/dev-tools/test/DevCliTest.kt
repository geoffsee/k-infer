package org.gsio.kinfer.devtools

import com.sun.net.httpserver.HttpServer
import java.net.InetSocketAddress
import java.net.URI
import java.nio.file.Files
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class DevCliTest {
    private val root = Files.createTempDirectory("dev-cli")
    private val commands = mutableListOf<List<String>>()

    private fun cli(vararg args: String) =
        runDevCli(args.toList(), root) { command, _ ->
            commands += command
            0
        }

    private fun json(text: String) = root.resolve("body-${text.hashCode()}.json").also { it.writeText(text) }.toString()

    @Test
    fun projectRootIsFoundFromSubdirectories() {
        root.resolve("project.yaml").writeText("modules:\n")
        val nested = Files.createDirectories(root.resolve("a/b"))
        assertEquals(root, projectRoot(nested))
        val outside = Files.createTempDirectory("no-project")
        assertEquals(outside, projectRoot(outside))
    }

    @Test
    fun usageErrorsExitTwo() {
        assertEquals(2, cli())
        assertEquals(2, cli("unknown"))
        assertEquals(2, cli("api-check", "health"))
        assertEquals(2, cli("model-store-e2e", "--x"))
        assertEquals(2, cli("lint", "extra"))
        assertEquals(2, cli("coverage", "--min-line-coverage", "abc"))
        assertEquals(2, cli("coverage", "--min-line-coverage", "101"))
        assertEquals(2, cli("check", "stray"))
        assertEquals(2, cli("api-check", "bogus", json("{}")))
        assertEquals(0, cli("--help"))
        assertTrue(commands.isEmpty())
    }

    @Test
    fun compatibilityCommandsDelegateToToolchain() {
        assertEquals(0, cli("lint"))
        assertEquals(0, cli("format"))
        assertEquals(0, cli("detekt"))
        val kotlin = root.resolve("kotlin").toString()
        assertEquals(listOf(listOf(kotlin, "check", "lint"), listOf(kotlin, "do", "format"), listOf(kotlin, "check", "detekt")), commands)
    }

    @Test
    fun qualityOptionsParseModulesBuildDirAndMinimum() {
        val options = qualityOptions(listOf("-m", "core", "--module=server", "--build-dir", "alt", "--min-line-coverage", "80"))
        assertEquals(listOf("core", "server"), options.modules)
        assertEquals(80.0, options.minimum)
        assertTrue(options.buildDir!!.isAbsolute)
        assertEquals(MIN_LINE_COVERAGE, qualityOptions(emptyList()).minimum)
        assertEquals(emptyList(), qualityOptions(emptyList()).layout)
    }

    @Test
    fun coverageFailuresAreReportedAsExitOne() {
        root.resolve("project.yaml").writeText("modules:\n")
        assertEquals(1, cli("coverage", "-m", "missing"))
        assertEquals(1, cli("check", "-m", "missing"))
    }

    @Test
    fun nativeCommandsAreForwarded() {
        assertEquals(2, cli("native"))
        // The pipeline reads the default lock under the repository root, which this temporary root lacks.
        assertEquals(1, cli("native", "assemble", "--mode", "none", "--output", root.resolve("out").toString()))
    }

    @Test
    fun apiChecksValidateHealthModelsAndChat() {
        val health =
            """{"serverReady":true,"modelReady":true,"mode":"triton-metal","tritonApiVersion":"1.0",""" +
                """"modelName":"m","modelLoad":{"state":"ready"}}"""
        assertEquals(0, cli("api-check", "health", json(health)))
        assertEquals(1, cli("api-check", "health", json(health.replace("\"modelReady\":true", "\"modelReady\":false"))))
        assertEquals(1, cli("api-check", "health", json("""{"serverReady":true}""")))
        assertEquals(0, cli("api-check", "models", json("""{"data":[{"id":"a"},{"id":"b@1"}]}""")))
        assertEquals(listOf("a", "b@1"), modelIds(decodeObject("""{"data":[{"id":"a"},{"id":"b@1"}]}""")))
        assertEquals(0, cli("api-check", "chat", json("""{"choices":[{"message":{"content":" ready "}}]}""")))
        assertEquals(1, cli("api-check", "chat", json("""{"choices":[{"message":{"content":"  "}}]}""")))
        assertEquals(1, cli("api-check", "chat", json("""{"choices":[]}""")))
        assertEquals(1, cli("api-check", "chat", root.resolve("absent.json").toString()))
        assertEquals(1, cli("api-check", "chat", json("not json")))
    }

    @Test
    fun seededStoreIsServedWithVerifiedManifestAndRejectsEscapes() {
        val store = root.resolve("store")
        seedModelStore(store)
        StoreServer(store).use { server ->
            val manifest = URI("${server.endpoint}/models/models/$MODEL/$VERSION/artifact.json").toURL().readText()
            val body = decodeObject(manifest)
            assertEquals(MODEL, body.text("modelId"))
            assertTrue(MODEL_FILES.keys.all { it in manifest })
            val weights = URI("${server.endpoint}/models/models/$MODEL/$VERSION/files/1/model.safetensors").toURL().readBytes()
            assertTrue(weights.contentEquals(MODEL_FILES.getValue("1/model.safetensors")))
            assertFailsWith<java.io.FileNotFoundException> { URI("${server.endpoint}/../etc/passwd").toURL().readText() }
            assertEquals(3, server.requests.get())
        }
    }

    @Test
    fun httpHelpersDecodeJsonReportStatusAndWaitWithBounds() {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/ok") {
            it.use { ex ->
                ex.sendResponseHeaders(200, 0)
                ex.responseBody.write("""{"message":"hi"}""".toByteArray())
            }
        }
        server.createContext("/bad") { it.use { ex -> ex.sendResponseHeaders(500, -1) } }
        server.start()
        try {
            val http = E2eHttp("http://127.0.0.1:${server.address.port}")
            assertEquals("hi", http.get("/ok").text("message"))
            assertEquals("hi", http.post("/ok", "{}").text("message"))
            assertFailsWith<IllegalStateException> { http.get("/bad") }
        } finally {
            server.stop(0)
        }
        assertFalse(E2eHttp("http://127.0.0.1:${server.address.port}").available())
        var calls = 0
        awaitCondition(1, "test") { ++calls == 2 }
        assertEquals(2, calls)
        assertFailsWith<IllegalStateException> { awaitCondition(0, "never") { false } }
    }
}
