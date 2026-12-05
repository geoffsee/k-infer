package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.ByteArrayOutputStream
import java.io.PrintStream
import java.nio.file.Files
import java.security.MessageDigest
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class NativeSupportTest {
    private val fixture = NativeFixture()
    private val root = fixture.root

    @AfterTest
    fun cleanup() = fixture.cleanup()

    @Test
    fun jsonMatchesCheckedInLockFormatting() {
        val value =
            buildJsonObject {
                put("b", JsonArray(emptyList()))
                put("a", buildJsonObject { put("x", 1) })
                put("e", JsonObject(emptyMap()))
                put("s", "quote\" slash\\ tab\t nl\n é \u0001 \u007f")
                put("n", JsonNull)
                put("t", true)
            }
        val expected =
            "{\n  \"a\": {\n    \"x\": 1\n  },\n  \"b\": [],\n  \"e\": {},\n  \"n\": null,\n" +
                "  \"s\": \"quote\\\" slash\\\\ tab\\t nl\\n \\u00e9 \\u0001 \\u007f\",\n  \"t\": true\n}"
        assertEquals(expected, formatJson(value, sortKeys = true))
        assertTrue(formatJson(value).startsWith("{\n  \"b\": []"))
    }

    @Test
    fun treeHashUsesPathComponentOrder() {
        fixture.write("tree/a/b", "1")
        fixture.write("tree/a-c", "2")
        val tree = root.resolve("tree")
        val expected = MessageDigest.getInstance("SHA-256")
        for (relative in listOf("a/b", "a-c")) {
            expected.update("$relative\u0000${digest(tree.resolve(relative))}\n".toByteArray())
        }
        assertEquals(expected.digest().joinToString("") { "%02x".format(it) }, treeHash(tree))
        assertEquals(treeHash(root.resolve("missing")), treeHash(Files.createDirectories(root.resolve("empty"))))
    }

    @Test
    fun versionsCompareNumerically() {
        assertTrue(compareVersions("2.39", "2.4") > 0)
        assertTrue(compareVersions("2.17", "2.17.1") < 0)
        assertEquals("27.2", maxVersion(listOf("14.0", "27.2", "15.1")))
    }

    @Test
    fun truthinessFollowsTheLockConventions() {
        assertFalse(JsonNull.truthy())
        assertFalse(JsonPrimitive(0).truthy())
        assertFalse(JsonPrimitive("").truthy())
        assertFalse(JsonArray(emptyList()).truthy())
        assertTrue(JsonPrimitive("x").truthy())
        assertTrue(JsonPrimitive(true).truthy())
    }

    @Test
    fun inspectsMachOLoadCommands() {
        val outputs =
            mapOf(
                "-hv" to "magic cputype\nMH_MAGIC_64 ARM64 ALL",
                "-l" to
                    "Load command 3\n          cmd LC_ID_DYLIB\n      cmdsize 48\n         name @rpath/liba.dylib (offset 24)\n" +
                    "Load command 4\n          cmd LC_RPATH\n      cmdsize 32\n         path /opt/lib (offset 12)\n" +
                    "Load command 5\n      cmd LC_BUILD_VERSION\n    minos 14.0\n",
                "-L" to "liba.dylib:\n\t@rpath/liba.dylib (compatibility version 1.0.0, current version 1.0.0)\n" +
                    "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1.0.0)\n",
            )
        val info = inspectBinary(root.resolve("liba.dylib"), MACOS_METAL) { outputs.getValue(it[1]) }
        assertEquals(BinaryInfo(listOf("/usr/lib/libSystem.B.dylib"), listOf("/opt/lib"), listOf("@rpath/liba.dylib"), "14.0"), info)
        val intel = assertFailsWith<NativeBundleException> { inspectBinary(root, MACOS_METAL) { "X86_64 ARM64" } }
        assertTrue("architecture" in intel.message.orEmpty())
        val noTarget = assertFailsWith<NativeBundleException> { inspectBinary(root, MACOS_METAL) { if (it[1] == "-hv") "ARM64" else "" } }
        assertTrue("deployment target" in noTarget.message.orEmpty())
    }

    @Test
    fun inspectsElfDynamicSection() {
        val outputs =
            mapOf(
                "-h" to "Class: ELF64\nMachine: AArch64",
                "-d" to " 0x1 (NEEDED) Shared library: [libtritonserver.so]\n 0x1d (RUNPATH) Library runpath: [\$ORIGIN]\n",
                "--version-info" to "GLIBC_2.17 GLIBC_2.34 GLIBCXX_3.4.30 CXXABI_1.3 GLIBCXX_3.4.30",
            )
        val info = inspectBinary(root.resolve("liba.so"), LINUX_CUDA) { outputs.getValue(it[1]) }
        assertEquals(listOf("libtritonserver.so"), info.dependencies)
        assertEquals(listOf("\$ORIGIN"), info.rpaths)
        assertEquals("2.34", info.baseline)
        assertEquals(listOf("CXXABI_1.3", "GLIBCXX_3.4.30"), info.symbolVersions)
        assertTrue("symbolVersions" in info.toJson())
        assertFailsWith<NativeBundleException> { inspectBinary(root, LINUX_CUDA) { "ELF32 ARM" } }
    }

    @Test
    fun processFailuresIncludeDiagnostics() {
        assertEquals("hi\n", runProcess(listOf("sh", "-c", "echo hi")))
        val error = assertFailsWith<NativeBundleException> { runProcess(listOf("sh", "-c", "echo out; echo err >&2; exit 3")) }
        assertTrue("Command failed: sh" in error.message.orEmpty() && "err" in error.message.orEmpty())
    }

    @Test
    fun commandLineParsing() {
        val line =
            CommandLine.parse(
                listOf("x", "--a=1", "--a", "2", "-m", "core", "--f"),
                mapOf("--a" to "--a", "-m" to "--module"),
                setOf("--f"),
            )
        assertEquals(listOf("x"), line.positional)
        assertEquals("2", line.value("--a"))
        assertEquals(listOf("core"), line.values("--module"))
        assertTrue(line.flag("--f"))
        assertFailsWith<UsageException> { CommandLine.parse(listOf("--nope"), emptyMap()) }
        assertFailsWith<UsageException> { CommandLine.parse(listOf("--a"), mapOf("--a" to "--a")) }
    }

    private fun cli(vararg args: String): Pair<Int, String> {
        val err = ByteArrayOutputStream()
        val status = runNativeCli(args.toList(), root, NativeHost(run = { "" }), PrintStream(err, true))
        return status to err.toString()
    }

    @Test
    fun cliValidatesArgumentsAndReportsFailures() {
        assertEquals(2, cli("assemble").first)
        assertEquals(2, cli("deploy", "--output", "o").first)
        assertEquals(2, cli("assemble", "--output", "o", "--mode", "windows").first)
        assertEquals(2, cli("build", "--output", "o", "--target", "x86").first)
        val (status, err) =
            cli(
                "assemble",
                "--lock",
                fixture.lockPath.toString(),
                "--output",
                root.resolve("o").toString(),
                "--mode",
                MACOS_METAL,
                "--bundles",
                root.toString(),
            )
        assertEquals(1, status)
        assertTrue(err.startsWith("Native bundle:"), err)
        val missingInputs = cli("build", "--lock", fixture.lockPath.toString(), "--output", root.resolve("o").toString())
        assertEquals(1, missingInputs.first)
        assertTrue("--inputs is required" in missingInputs.second)
    }

    @Test
    fun cliAssemblesAndAudits() {
        fixture.bundle(LINUX_CUDA)
        val output = root.resolve("dist")
        val (status, err) =
            cli(
                "assemble",
                "--lock",
                fixture.lockPath.toString(),
                "--bundles",
                root.resolve("bundles").toString(),
                "--mode",
                LINUX_CUDA,
                "--output",
                output.toString(),
                "--development",
            )
        assertEquals(0, status, err)
        assertTrue(Files.isRegularFile(output.resolve("native/$LINUX_CUDA/manifest.json")))
        assertEquals(0, cli("assemble", "--lock", fixture.lockPath.toString(), "--output", output.toString()).first)
        assertFalse(Files.exists(output.resolve("native")))
        val report = root.resolve("audit.json")
        assertEquals(
            0,
            cli("audit", "--target", LINUX_CUDA, "--audit-path", root.resolve("missing").toString(), "--output", report.toString()).first,
        )
        assertTrue(Files.readString(report).contains("\"observations\": []"))
        Files.writeString(fixture.lockPath, "{}")
        assertEquals(1, cli("acquire", "--lock", fixture.lockPath.toString(), "--inputs", root.toString(), "--output", "x").first)
    }
}
