package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.nio.file.Files
import java.nio.file.Path

private fun isNativeName(name: String) = name.endsWith(".so") || name.endsWith(".dylib") || ".so." in name || ".dylib" in name

private fun NativeHost.observe(
    path: Path,
    target: String,
    base: Map<String, JsonElement>,
): JsonObject {
    val info =
        try {
            inspect(path, target).toJson()
        } catch (error: IllegalArgumentException) {
            JsonObject(mapOf("error" to JsonPrimitive(error.message.orEmpty())))
        }
    return JsonObject(base + info)
}

/** Records observed dependencies and ABI baselines of explicit inputs. Observations never approve anything. */
fun NativeHost.audit(
    paths: List<Path>,
    target: String,
    output: Path,
) {
    checkTarget(target)
    val entries = mutableListOf<JsonObject>()
    for (root in paths) {
        val candidates = if (Files.isRegularFile(root)) listOf(root) else walkSorted(root)
        for (path in candidates.filter(Files::isRegularFile)) {
            val name = path.fileName.toString()
            if (name.endsWith(".jar")) {
                entries += auditJar(path, target)
            } else if (isNativeName(name)) {
                entries += observe(path, target, mapOf("input" to JsonPrimitive(name), "sha256" to JsonPrimitive(digest(path))))
            }
        }
    }
    val report =
        JsonObject(
            linkedMapOf(
                "platform" to JsonPrimitive(target),
                "releaseApproved" to JsonPrimitive(false),
                "observations" to JsonArray(entries),
            ),
        )
    output.writeJson(report)
}

private fun NativeHost.auditJar(
    path: Path,
    target: String,
): List<JsonObject> {
    val input = JsonPrimitive(path.fileName.toString())
    openZip(path).use { archive ->
        val natives = archive.entries.toList().filter { it.name.endsWith(".so") || it.name.endsWith(".dylib") }
        val summary =
            JsonObject(
                linkedMapOf(
                    "input" to input,
                    "sha256" to JsonPrimitive(digest(path)),
                    "nativeEntries" to JsonArray(natives.map { JsonPrimitive(it.name) }),
                ),
            )
        return listOf(summary) +
            natives.map { entry ->
                if (entry.size > LIMIT) fail("Oversized audit jar entry")
                val temporary = Files.createTempDirectory("native-audit-")
                try {
                    val extracted = temporary.resolve(baseName(entry.name))
                    archive.getInputStream(entry).use { Files.copy(it, extracted) }
                    val base = mapOf("input" to input, "entry" to JsonPrimitive(entry.name), "sha256" to JsonPrimitive(digest(extracted)))
                    observe(extracted, target, base)
                } finally {
                    deleteTree(temporary)
                }
            }
    }
}
