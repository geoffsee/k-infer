package org.gsio.kinfer.quality

import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class QualitySourcesTest {
    @Test
    fun discoversAllPlatformsAndTestsWithoutBuildOutput() {
        withTemporaryDirectory { root ->
            val expected = listOf("src/A.kt", "src@jvm/B.kt", "src@wasmJs/C.kt", "test/D.kt", "test@wasmJs/E.kt")
            (expected + listOf("build/Generated.kt", "resources/F.kt", "src/README.md", "src-extra/G.kt")).forEach { name ->
                val file = root.resolve(name)
                Files.createDirectories(file.parent)
                Files.writeString(file, "")
            }
            assertEquals(expected, kotlinFiles(root).map { root.relativize(it).toString() })
        }
    }

    @Test
    fun emptyModuleSkipsTools() {
        withTemporaryDirectory { root ->
            assertTrue(sourceRoots(root).isEmpty())
            val absent = root.resolve("absent")
            lint(root, absent, absent, root.toString())
            detekt(root, absent, absent, absent, root.toString())
        }
    }

    @Test
    fun commandPreservesArgumentsAndProjectDirectory() {
        val root = Path.of("/project with spaces")
        val jar = root.resolve("tool.jar")
        executeTool(jar, root.toString(), listOf("--input", "src/A file.kt")) { command, directory ->
            assertEquals(root, directory)
            assertEquals(listOf("-jar", jar.toString(), "--input", "src/A file.kt"), command.drop(1))
            assertTrue(command.first().endsWith("/bin/java"))
            0
        }
    }

    @Test
    fun propagatesNonzeroExitCodes() {
        val error =
            assertFailsWith<IllegalStateException> {
                executeTool(Path.of("tool.jar"), "/", emptyList()) { _, _ -> 2 }
            }
        assertTrue(error.message.orEmpty().contains("exit code 2"))
    }
}

internal fun withTemporaryDirectory(action: (Path) -> Unit) {
    val root = Files.createTempDirectory("quality-test-")
    try {
        action(root)
    } finally {
        root.toFile().deleteRecursively()
    }
}
