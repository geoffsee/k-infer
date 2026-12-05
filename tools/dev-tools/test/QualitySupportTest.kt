package org.gsio.kinfer.devtools

import org.gsio.kinfer.nativetools.digest
import java.nio.file.Files
import java.nio.file.Path
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.io.path.readText
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

internal fun reportXml(
    covered: Int,
    missed: Int,
    files: String = "",
): String =
    """<report name="r">$files<counter type="INSTRUCTION" missed="1" covered="1"/>""" +
        """<counter type="LINE" missed="$missed" covered="$covered"/></report>"""

internal fun writeJar(
    path: Path,
    names: List<String>,
) {
    Files.createDirectories(path.parent)
    ZipOutputStream(Files.newOutputStream(path)).use { zip ->
        names.forEach {
            zip.putNextEntry(ZipEntry(it))
            zip.write(byteArrayOf(1))
            zip.closeEntry()
        }
    }
}

class QualitySupportTest {
    private val root = Files.createTempDirectory("quality-test")

    private fun module(
        name: String,
        yaml: String,
    ): Path = Files.createDirectories(root.resolve(name)).also { it.resolve("module.yaml").writeText(yaml) }

    @Test
    fun layoutIncludesOnlyDeclaredJvmModulesAndJvmSources() {
        root.resolve("project.yaml").writeText("modules:\n  - app/shared\n  - ./server\n  - web\n\nplugins:\n  - ./plugins/x\n")
        val shared = module("app/shared", "product:\n  type: kmp/lib\n  platforms: [jvm, wasmJs]\n")
        val server = module("server", "product: jvm/app\n")
        val web = module("web", "product: wasm-js/app\n")
        val jvmBlock = module("other", "product:\n  type: jvm/lib\n")
        listOf("src", "src@jvm", "src@wasmJs", "test@wasmJs", "build").forEach { Files.createDirectory(shared.resolve(it)) }
        assertEquals(listOf("app/shared", "server", "web"), projectModules(root))
        assertTrue(isJvmModule(shared))
        assertTrue(isJvmModule(server))
        assertTrue(isJvmModule(jvmBlock))
        assertFalse(isJvmModule(web))
        assertEquals(listOf("src", "src@jvm"), sourceDirs(shared, "src").map { it.fileName.toString() })
        assertFalse(hasTests(shared))
        val test = Files.createDirectory(shared.resolve("test@jvm"))
        test.resolve("Test.kt").writeText("")
        assertTrue(hasTests(shared))
    }

    @Test
    fun toolsArePinnedAndCacheIsVerifiedRepairedAndReused() {
        val repo = Files.createDirectories(root.resolve("repo/g/a/1"))
        val source = repo.resolve("a-1.jar").also { it.writeText("jar bytes") }
        val pin = PinnedTool("g/a/1/a-1.jar", digest(source))
        val cache = root.resolve("cache")
        val base =
            root
                .resolve("repo")
                .toUri()
                .toString()
                .trimEnd('/')
        val target = ensureTool(pin, cache, base)
        assertEquals("jar bytes", target.readText())
        target.writeText("tampered")
        assertEquals("jar bytes", ensureTool(pin, cache, base).readText())
        Files.delete(source)
        assertEquals(target, ensureTool(pin, cache, base))
        KOVER_TOOLS.values.forEach {
            assertTrue(it.artifact.endsWith(".jar"))
            assertTrue(it.sha256.matches(Regex("[0-9a-f]{64}")))
        }
    }

    @Test
    fun mismatchedDownloadLeavesNoPartialFilesOrDamagedCache() {
        val repo = Files.createDirectory(root.resolve("repo"))
        repo.resolve("a.jar").writeText("bad")
        val cache = root.resolve("cache")
        assertFailsWith<IllegalStateException> {
            ensureTool(PinnedTool("a.jar", "0".repeat(64)), cache, repo.toUri().toString().trimEnd('/'))
        }
        assertEquals(0, Files.list(cache).use { it.count() })
        cache.resolve("a.jar").writeText("existing")
        assertFailsWith<IllegalStateException> {
            ensureTool(PinnedTool("a.jar", "0".repeat(64)), cache, repo.toUri().toString().trimEnd('/'))
        }
        assertEquals("existing", cache.resolve("a.jar").readText())
    }

    @Test
    fun extractsOnlySafeOriginalClasses() {
        val jar = root.resolve("m.jar")
        writeJar(
            jar,
            listOf("org/A.class", "META-INF/versions/9/org/B.class", "module-info.class", "res/x.xml", "../evil.class", "/abs.class"),
        )
        val destination = root.resolve("out")
        assertEquals(1, extractClasses(jar, destination))
        assertTrue(Files.isRegularFile(destination.resolve("org/A.class")))
        assertFalse(Files.exists(root.resolve("evil.class")))
    }

    @Test
    fun thresholdUsesTopLevelCounterAndSupportsCustomMinimum() {
        val xml = root.resolve("report.xml")
        for ((covered, minimum, expected) in listOf(
            Triple(699, 70.0, 1),
            Triple(700, 70.0, 0),
            Triple(899, 90.0, 1),
            Triple(900, 90.0, 0),
        )) {
            xml.writeText(reportXml(covered, 1000 - covered))
            assertEquals(expected, enforceThreshold(xml, minimum))
        }
        val files = """<package name="p"><sourcefile name="X.kt"><counter type="LINE" missed="50" covered="0"/></sourcefile></package>"""
        xml.writeText(reportXml(3, 1, files))
        assertEquals(LineCoverage(3, 1), lineCoverage(xml))
        assertEquals(75.0, lineCoverage(xml).percent)
        assertEquals(listOf(FileCoverage(50, 0, "p/X.kt")), fileCoverage(xml))
    }

    @Test
    fun missingEmptyAndNegativeCountersFail() {
        val xml = root.resolve("r.xml")
        listOf("<report/>", reportXml(0, 0), reportXml(-1, 3)).forEach {
            xml.writeText(it)
            assertFailsWith<IllegalStateException> { lineCoverage(xml) }
        }
    }

    @Test
    fun checksRunAllStepsAndPropagateEveryFailure() {
        val calls = mutableListOf<String>()
        val steps =
            linkedMapOf<String, () -> Int>(
                "lint" to {
                    calls += "lint"
                    1
                },
                "detekt" to {
                    calls += "detekt"
                    error("boom")
                },
                "io" to {
                    calls += "io"
                    throw java.io.IOException("absent")
                },
                "coverage" to {
                    calls += "coverage"
                    0
                },
            )
        assertEquals(1, runChecks(steps))
        assertEquals(listOf("lint", "detekt", "io", "coverage"), calls)
        assertEquals(0, runChecks(mapOf("lint" to { 0 }, "coverage" to { 0 })))
    }
}
