package org.gsio.kinfer.devtools

import java.nio.file.Files
import java.nio.file.Path
import java.util.zip.ZipFile
import kotlin.io.path.readText

internal fun projectModules(root: Path): List<String> {
    var inside = false
    return root
        .resolve("project.yaml")
        .readText()
        .lineSequence()
        .mapNotNull { line ->
            if (line.firstOrNull()?.isWhitespace() == false) {
                inside = line.trim() == "modules:"
                null
            } else if (inside) {
                Regex("""^\s+-\s+(\S+)\s*$""")
                    .matchEntire(line)
                    ?.groupValues
                    ?.get(1)
                    ?.removePrefix("./")
            } else {
                null
            }
        }.toList()
}

internal fun isJvmModule(directory: Path): Boolean {
    val yaml = directory.resolve("module.yaml").readText()
    val product = Regex("""(?m)^product:\s*(\S+)\s*$""").find(yaml)?.groupValues?.get(1)
    if (product != null) return product.startsWith("jvm/")
    val type = Regex("""(?m)^\s+type:\s*(\S+)""").find(yaml)?.groupValues?.get(1)
    val platforms = Regex("""(?m)^\s+platforms:\s*\[([^]]*)]""").find(yaml)?.groupValues?.get(1)
    return type?.startsWith("jvm/") == true || platforms?.split(",")?.any { it.trim() == "jvm" } == true
}

internal fun sourceDirs(
    directory: Path,
    kind: String,
): List<Path> =
    Files.list(directory).use { paths ->
        paths
            .filter {
                val parts = it.fileName.toString().split("@", limit = 2)
                Files.isDirectory(it) && parts.first() == kind && (parts.size == 1 || parts.last() == "jvm")
            }.sorted()
            .toList()
    }

internal fun hasTests(directory: Path): Boolean =
    sourceDirs(directory, "test").any { source ->
        Files.walk(source).use { paths -> paths.anyMatch { Files.isRegularFile(it) && it.toString().endsWith(".kt") } }
    }

private fun isOriginalClass(name: String): Boolean =
    name.endsWith(".class") &&
        !name.startsWith("META-INF/") &&
        !name.endsWith("module-info.class") &&
        !name.startsWith("/") &&
        ".." !in name.split("/")

internal fun extractClasses(
    jar: Path,
    destination: Path,
): Int {
    var count = 0
    ZipFile(jar.toFile()).use { archive ->
        for (entry in archive.entries().asSequence()) {
            val name = entry.name
            val target = destination.resolve(name.removePrefix("/")).normalize()
            if (!isOriginalClass(name) || !target.startsWith(destination)) continue
            Files.createDirectories(target.parent)
            archive.getInputStream(entry).use { Files.copy(it, target) }
            count++
        }
    }
    return count
}
