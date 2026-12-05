package org.gsio.kinfer.nativetools

import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

private const val MAX_PATH_LENGTH = 240

fun digest(path: Path): String {
    val hash = MessageDigest.getInstance("SHA-256")
    Files.newInputStream(path).use { input ->
        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
        var size = input.read(buffer)
        while (size >= 0) {
            hash.update(buffer, 0, size)
            size = input.read(buffer)
        }
    }
    return hash.digest().joinToString("") { "%02x".format(it) }
}

/** Validates a manifest/lock relative path and returns it as a relative [Path]. */
fun safePath(value: String?): Path {
    val unsafe =
        value.isNullOrEmpty() ||
            value.length > MAX_PATH_LENGTH ||
            listOf("\\", ":", "\u0000").any { it in value } ||
            value.startsWith("/") ||
            value.split("/").any { it in setOf("", ".", "..") }
    if (unsafe) fail("Unsafe bundle path: $value")
    return Path.of(value)
}

/**
 * Resolves a lock-declared input: either explicitly absolute, or relative to the inputs root.
 * Relative entries cannot escape the root; absolute entries are explicit, pinned by SHA-256, and never produced by discovery.
 */
fun inputPath(
    root: Path,
    value: String?,
): Path {
    if (value != null && value.startsWith("/")) {
        val path = Path.of(value)
        if (!Files.exists(path)) fail("Explicit input does not exist: $value")
        return path
    }
    val path = root.resolve(safePath(value))
    if (!resolveLoose(path).startsWith(resolveLoose(root))) fail("Input escapes explicit root: $value")
    return path
}

/** Follows symlinks in the existing prefix of [path] and keeps the nonexistent remainder lexical. */
internal fun resolveLoose(path: Path): Path {
    val absolute = path.toAbsolutePath().normalize()
    var existing: Path? = absolute
    val rest = ArrayDeque<Path>()
    while (existing != null && !Files.exists(existing)) {
        existing.fileName?.let { rest.addFirst(it) }
        existing = existing.parent
    }
    var result = existing?.toRealPath() ?: absolute.root
    rest.forEach { result = result.resolve(it.toString()) }
    return result.normalize()
}

private val componentOrder =
    Comparator<Path> { a, b ->
        val left = a.map(Path::toString)
        val right = b.map(Path::toString)
        left.zip(right).map { (l, r) -> l.compareTo(r) }.firstOrNull { it != 0 } ?: left.size.compareTo(right.size)
    }

/** Every entry below [root] without following symlinks, sorted component by component. */
internal fun walkSorted(root: Path): List<Path> {
    if (!Files.isDirectory(root)) return emptyList()
    return Files.walk(root).use { paths -> paths.filter { it != root }.toList() }.sortedWith(componentOrder)
}

internal fun Path.posixRelativeTo(root: Path): String = root.relativize(this).joinToString("/")

/** SHA-256 over sorted relative paths and file digests; the format is shared with recorded build evidence. */
fun treeHash(root: Path): String {
    val hash = MessageDigest.getInstance("SHA-256")
    for (path in walkSorted(root)) {
        if (Files.isSymbolicLink(path)) fail("SDK tree must have materialized, pinned files, not symlinks: $path")
        if (Files.isRegularFile(path)) {
            hash.update((path.posixRelativeTo(root) + "\u0000" + digest(path) + "\n").toByteArray())
        }
    }
    return hash.digest().joinToString("") { "%02x".format(it) }
}

internal fun copyTree(
    source: Path,
    destination: Path,
) {
    Files.createDirectories(destination)
    for (path in walkSorted(source)) {
        val target = destination.resolve(source.relativize(path).toString())
        if (Files.isDirectory(path)) {
            Files.createDirectories(target)
        } else {
            Files.copy(path, target, StandardCopyOption.COPY_ATTRIBUTES)
        }
    }
}

internal fun deleteTree(path: Path) {
    if (Files.exists(path) || Files.isSymbolicLink(path)) path.toFile().deleteRecursively()
}
