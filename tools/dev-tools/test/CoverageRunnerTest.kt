package org.gsio.kinfer.devtools

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.readLines
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class CoverageRunnerTest {
    private val root = Files.createTempDirectory("coverage-run")
    private val commands = mutableListOf<List<String>>()
    private var testStatus = 0
    private var covered = 80
    private var record = true
    private var jarStatus = 0
    private var reportStatus = 0
    private var toolchainStatus = 0

    init {
        root.resolve("project.yaml").writeText("modules:\n  - lib\n  - app\n")
        for (module in listOf("lib", "app")) {
            val dir = Files.createDirectories(root.resolve("$module/src"))
            dir.resolve("Main.kt").writeText("")
            root.resolve("$module/module.yaml").writeText("product: jvm/lib\n")
        }
        Files.createDirectories(root.resolve("lib/test")).resolve("LibTest.kt").writeText("")
    }

    private fun fakeRun(
        args: List<String>,
        cwd: Path,
    ): Int {
        assertEquals(root, cwd)
        commands += args
        val build = args.indexOf("--build-dir").takeIf { it >= 0 }?.let { Path.of(args[it + 1]) } ?: root.resolve("build")
        return when (args[1]) {
            "test" -> {
                val argFile = Path.of(args.last().substringAfter("=file:"))
                if (record) Path.of(argFile.readLines().first().substringAfter("=")).writeText("ic")
                assertTrue("report.append=false" in argFile.readLines())
                testStatus
            }

            "task" -> {
                val name = args.last().split(":")[1]
                writeJar(build.resolve("tasks/_${name}_jarJvm/$name-jvm.jar"), listOf("org/$name/K.class"))
                jarStatus
            }

            "check" -> {
                toolchainStatus
            }

            else -> {
                Path.of(args[args.indexOf("--xml") + 1]).writeText(reportXml(covered, 100 - covered))
                reportStatus
            }
        }
    }

    private fun runner() = CoverageRunner(root, ::fakeRun) { Path.of("/tools/$it.jar") }

    @Test
    fun freshTestsAndReportsMeasureAllJvmModules() {
        val stale = Files.createDirectories(root.resolve("build/reports/kover")).resolve("stale.txt").also { it.writeText("old") }
        assertEquals(0, runner().coverage(QualityOptions()))
        assertFalse(Files.exists(stale))
        val tests = commands.filter { it[1] == "test" }
        assertEquals(listOf("lib"), tests.map { it[it.indexOf("-m") + 1] })
        val report = commands.first { "report" in it }
        val classfiles = report.indices.filter { report[it] == "--classfiles" }.map { Path.of(report[it + 1]).fileName.toString() }
        assertEquals(listOf("lib", "app"), classfiles)
        assertTrue("*\$\$serializer" in report)
        assertTrue("org.gsio.kkt.resources.*" in report)
    }

    @Test
    fun lowCoverageFails() {
        covered = 69
        assertEquals(1, runner().coverage(QualityOptions()))
    }

    @Test
    fun failedTestsFailEvenIfDataWasRecorded() {
        testStatus = 1
        assertFailsWith<IllegalStateException> { runner().coverage(QualityOptions()) }
        assertEquals(1, commands.size)
    }

    @Test
    fun missingDataUnknownModulesAndModulesWithoutTestsFail() {
        assertFailsWith<IllegalStateException> { runner().coverage(QualityOptions(modules = listOf("unknown"))) }
        assertTrue(commands.isEmpty())
        assertFailsWith<IllegalStateException> { runner().coverage(QualityOptions(modules = listOf("app"))) }
        record = false
        assertFailsWith<IllegalStateException> { runner().coverage(QualityOptions()) }
    }

    @Test
    fun moduleFilterAndAlternateBuildDirectoryReachEveryCommand() {
        val build = root.resolve("alt")
        assertEquals(0, runner().coverage(QualityOptions(buildDir = build, modules = listOf("lib"))))
        val toolchain = commands.filter { it.first() != "java" }
        assertEquals(2, toolchain.size)
        assertTrue(toolchain.all { "--build-dir" in it && build.toString() in it })
        assertTrue(Files.isRegularFile(build.resolve("reports/kover/report.xml")))
        assertFalse(Files.exists(root.resolve("build")))
    }

    @Test
    fun jarAndReportFailuresPropagate() {
        jarStatus = 1
        assertFailsWith<IllegalStateException> { runner().coverage(QualityOptions()) }
        jarStatus = 0
        reportStatus = 1
        assertFailsWith<IllegalStateException> { runner().coverage(QualityOptions()) }
    }

    @Test
    fun combinedCheckRunsCoverageAfterToolchainFailureAndPreservesOptions() {
        toolchainStatus = 1
        val build = root.resolve("alt")
        assertEquals(1, runner().check(QualityOptions(buildDir = build, modules = listOf("lib"))))
        assertEquals(listOf(root.resolve("kotlin").toString(), "check", "--build-dir", build.toString(), "-m", "lib"), commands.first())
        assertTrue(commands.any { "report" in it })
    }
}
