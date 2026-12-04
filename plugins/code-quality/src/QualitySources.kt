package org.gsio.kinfer.quality

import java.nio.file.Files
import java.nio.file.Path

internal fun sourceRoots(moduleRoot: Path): List<Path> =
    Files.list(moduleRoot).use { children ->
        children
            .filter { Files.isDirectory(it) && it.fileName.toString().substringBefore('@') in setOf("src", "test") }
            .sorted()
            .toList()
    }

internal fun kotlinFiles(moduleRoot: Path): List<Path> =
    sourceRoots(moduleRoot).flatMap { root ->
        Files.walk(root).use { files ->
            files.filter { Files.isRegularFile(it) && it.fileName.toString().endsWith(".kt") }.sorted().toList()
        }
    }

internal fun executeTool(
    jar: Path,
    projectRoot: String,
    arguments: List<String>,
    start: (List<String>, Path) -> Int = { command, directory ->
        ProcessBuilder(command)
            .directory(directory.toFile())
            .inheritIO()
            .start()
            .waitFor()
    },
) {
    val java = Path.of(System.getProperty("java.home"), "bin", "java").toString()
    val status = start(listOf(java, "-jar", jar.toString()) + arguments, Path.of(projectRoot))
    check(status == 0) { "Quality tool failed with exit code $status. See diagnostics above." }
}
