package org.gsio.kinfer.nativebuild

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class NativeTasksTest {
    private val moduleRoot = createTempDirectory("plugin-module")
    private val lock = moduleRoot.resolve("dependencies.lock.json")
    private val noEnv: (String) -> String? = { null }

    private fun settings(assemblyMode: String) =
        object : Settings {
            override val mode: String get() = assemblyMode
        }

    private class Call(
        val lock: Path,
        val bundles: Path,
        val output: Path,
        val mode: String,
        val development: Boolean,
    )

    @Test
    fun assemblyWithoutANativeModeRemovesAnyEmbeddedBundle() {
        val outputDir = createTempDirectory("plugin-output")
        Files.createDirectories(outputDir.resolve("native/macos-arm64-metal"))
        var called = false
        assembleDistribution(moduleRoot, lock, outputDir, object : Settings {}, noEnv) { _, _, _, _, _ -> called = true }
        assertFalse(Files.exists(outputDir.resolve("native")), "echo/cloud-only builds must embed nothing")
        assertFalse(called, "the pipeline must not run for mode=none")
    }

    @Test
    fun assemblyPassesTheResolvedBundleDirectoryAndModeToThePipeline() {
        val outputDir = createTempDirectory("plugin-output")
        val calls = mutableListOf<Call>()
        assembleDistribution(moduleRoot, lock, outputDir, settings("embedded"), noEnv) { l, b, o, m, d -> calls += Call(l, b, o, m, d) }
        val call = calls.single()
        assertEquals(lock, call.lock)
        assertEquals(moduleRoot.resolve("../native/bundles").normalize(), call.bundles)
        assertEquals("embedded", call.mode)
        assertEquals(outputDir, call.output)
        assertFalse(call.development, "unapproved bundles are embedded only on explicit request")
    }

    @Test
    fun environmentOverridesSelectModeBundlesAndDevelopment() {
        val env =
            mapOf(
                "K_INFER_NATIVE_MODE" to "universal",
                "K_INFER_NATIVE_BUNDLES" to "/abs/bundles",
                "K_INFER_NATIVE_DEVELOPMENT" to "true",
            )
        val calls = mutableListOf<Call>()
        assembleDistribution(moduleRoot, lock, moduleRoot, settings("embedded"), env::get) { l, b, o, m, d -> calls += Call(l, b, o, m, d) }
        assertEquals(Path.of("/abs/bundles"), calls.single().bundles)
        assertEquals("universal", calls.single().mode)
        assertTrue(calls.single().development)
    }

    @Test
    fun aFailingPipelineFailsTheTask() {
        Files.writeString(lock, "{}")
        val error =
            assertFailsWith<IllegalStateException> {
                assembleDistribution(moduleRoot, lock, createTempDirectory("plugin-output"), settings("macos-arm64-metal"), noEnv)
            }
        assertTrue(error.message!!.contains("Native assemble failed"), error.message)
        val missing =
            assertFailsWith<IllegalStateException> {
                assembleDistribution(moduleRoot, moduleRoot.resolve("absent.json"), moduleRoot, settings("universal"), noEnv)
            }
        assertTrue(missing.message!!.contains("Native assemble failed"), missing.message)
    }

    @Test
    fun buildAndPackageRefuseToRunWithoutPinnedInputs() {
        if (System.getenv("K_INFER_NATIVE_INPUTS") != null) return
        val outputDir = createTempDirectory("plugin-output")
        val build =
            assertFailsWith<IllegalStateException> {
                nativeBuild(moduleRoot, moduleRoot.resolve("../kernels").normalize(), lock, outputDir, object : Settings {})
            }
        assertTrue(build.message!!.contains("K_INFER_NATIVE_INPUTS"), build.message)

        val pack =
            assertFailsWith<IllegalStateException> {
                dependencyPackage(moduleRoot, lock, outputDir, outputDir, object : Settings {})
            }
        assertTrue(pack.message!!.contains("K_INFER_NATIVE_INPUTS"), pack.message)
    }
}
