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

    /** A stand-in bundle pipeline: records the arguments it was invoked with, then exits with [exitCode]. */
    private fun pipeline(exitCode: Int = 0): Path {
        val script = moduleRoot.resolve("native_bundle_$exitCode.py")
        Files.write(
            script,
            """
            import pathlib, sys

            args = sys.argv[1:]
            output = pathlib.Path(args[args.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            (output / "argv.txt").write_text("\n".join(args))
            sys.exit($exitCode)
            """.trimIndent().toByteArray(),
        )
        return script
    }

    private fun settings(assemblyMode: String) =
        object : Settings {
            override val mode: String get() = assemblyMode
        }

    @Test
    fun assemblyWithoutANativeModeRemovesAnyEmbeddedBundle() {
        if (System.getenv("K_INFER_NATIVE_MODE") != null) return
        val outputDir = createTempDirectory("plugin-output")
        Files.createDirectories(outputDir.resolve("native/macos-arm64-metal"))
        distributionAssembly(
            moduleRoot = moduleRoot,
            lock = lock,
            pipeline = pipeline(),
            outputDir = outputDir,
            settings = object : Settings {},
        )
        assertFalse(Files.exists(outputDir.resolve("native")), "echo/cloud-only builds must embed nothing")
        assertFalse(Files.exists(outputDir.resolve("argv.txt")), "the pipeline must not run for mode=none")
    }

    @Test
    fun assemblyPassesTheResolvedBundleDirectoryAndModeToThePipeline() {
        if (System.getenv("K_INFER_NATIVE_MODE") != null || System.getenv("K_INFER_NATIVE_BUNDLES") != null) return
        val outputDir = createTempDirectory("plugin-output")
        distributionAssembly(
            moduleRoot = moduleRoot,
            lock = lock,
            pipeline = pipeline(),
            outputDir = outputDir,
            settings = settings("embedded"),
        )
        val argv = Files.readString(outputDir.resolve("argv.txt")).lines()
        assertEquals("assemble", argv.first())
        assertEquals(moduleRoot.parent.toString(), argv[argv.indexOf("--repo") + 1])
        assertEquals(lock.toString(), argv[argv.indexOf("--lock") + 1])
        assertEquals(moduleRoot.resolve("../native/bundles").normalize().toString(), argv[argv.indexOf("--bundles") + 1])
        assertEquals("embedded", argv[argv.indexOf("--mode") + 1])
        assertEquals(outputDir.toString(), argv[argv.indexOf("--output") + 1])
        assertFalse("--development" in argv, "unapproved bundles are embedded only on explicit request")
    }

    @Test
    fun aFailingPipelineFailsTheTask() {
        if (System.getenv("K_INFER_NATIVE_MODE") != null) return
        val outputDir = createTempDirectory("plugin-output")
        val error =
            assertFailsWith<IllegalStateException> {
                distributionAssembly(
                    moduleRoot = moduleRoot,
                    lock = lock,
                    pipeline = pipeline(exitCode = 7),
                    outputDir = outputDir,
                    settings = settings("embedded"),
                )
            }
        assertTrue(error.message!!.contains("Native assemble failed"), error.message)
    }

    @Test
    fun buildAndPackageRefuseToRunWithoutPinnedInputs() {
        if (System.getenv("K_INFER_NATIVE_INPUTS") != null) return
        val outputDir = createTempDirectory("plugin-output")
        val build =
            assertFailsWith<IllegalStateException> {
                nativeBuild(
                    moduleRoot = moduleRoot,
                    sources = moduleRoot.resolve("../kernels").normalize(),
                    lock = lock,
                    pipeline = pipeline(),
                    outputDir = outputDir,
                    settings = object : Settings {},
                )
            }
        assertTrue(build.message!!.contains("K_INFER_NATIVE_INPUTS"), build.message)

        val pack =
            assertFailsWith<IllegalStateException> {
                dependencyPackage(
                    moduleRoot = moduleRoot,
                    lock = lock,
                    pipeline = pipeline(),
                    buildOutput = outputDir,
                    outputDir = outputDir,
                    settings = object : Settings {},
                )
            }
        assertTrue(pack.message!!.contains("K_INFER_NATIVE_INPUTS"), pack.message)
    }
}
