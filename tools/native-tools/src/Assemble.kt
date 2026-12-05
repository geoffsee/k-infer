package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.nio.file.Files
import java.nio.file.Path

/** Verifies a completed bundle: hashes, sizes, no symlinks or unmanifested files, license evidence, and JNI stack. */
fun verifyBundle(
    bundlePath: Path,
    target: String,
    release: Boolean = true,
): JsonObject {
    // OS-chosen ancestors such as macOS /var may be symlinks. Reject links within the bundle.
    val bundle = bundlePath.toRealPath()
    val raw = Files.readAllBytes(bundle.resolve("manifest.json"))
    if (raw.size > MAX_MANIFEST_BYTES) fail("Oversized native manifest")
    val manifest = Json.parseToJsonElement(raw.decodeToString()).asObject("manifest")
    val matches = manifest["schema"]?.toString() == "1" && manifest["platform"].stringOrNull() == target
    if (!matches || (release && !manifest["releaseApproved"].truthy())) {
        fail("Bundle not approved for release or wrong platform: $target")
    }
    val paths = verifyFiles(bundle, manifest)
    val contents = walkSorted(bundle)
    if (contents.any(Files::isSymbolicLink)) fail("Native bundle contains a symlink")
    val actual = contents.filterNot(Files::isDirectory).map { it.posixRelativeTo(bundle) }.toSet()
    if (actual != paths + "manifest.json") fail("Unmanifested native contents")
    verifyComponents(manifest, paths)
    verifyLayout(manifest, paths, target)
    return manifest
}

private fun verifyFiles(
    bundle: Path,
    manifest: JsonObject,
): Set<String> {
    val paths = mutableSetOf<String>()
    var total = 0L
    for (element in manifest.arr("files")) {
        val entry = element.asObject("file")
        val relative = entry["path"].stringOrNull()
        val path = bundle.resolve(safePath(relative))
        val size = (entry["size"] as? JsonPrimitive)?.takeIf { !it.isString }?.content?.toLongOrNull()
        if (size == null || size !in 0..LIMIT || !SHA256.matches(entry["sha256"].stringOrNull() ?: "")) {
            fail("Invalid native file metadata")
        }
        val linked = generateSequence(path) { it.parent }.takeWhile { it.startsWith(bundle) }.any(Files::isSymbolicLink)
        if (!paths.add(relative!!) || linked) fail("Duplicate/symlink native entry")
        total += size
        if (Files.size(path) != size || digest(path) != entry["sha256"].stringOrNull()) fail("Corrupt bundle: $path")
    }
    if (total > LIMIT || paths.size > MAX_BUNDLE_FILES) fail("Oversized bundle")
    return paths
}

private fun verifyComponents(
    manifest: JsonObject,
    paths: Set<String>,
) {
    for (element in manifest.arr("components")) {
        val component = element.asObject("component")
        val licenses = component["licenses"]
        val evidenced =
            component["version"].truthy() && component["provenance"].truthy() && licenses.truthy() &&
                component.arr("licenses").all { it.stringOrNull().let { p -> p != null && p in paths && p.startsWith("licenses/") } }
        if (!evidenced) fail("Missing component redistribution evidence")
    }
}

private fun verifyLayout(
    manifest: JsonObject,
    paths: Set<String>,
    target: String,
) {
    val loadOrder = (manifest["loadOrder"] as? kotlinx.serialization.json.JsonArray).orEmpty().map { it.stringOrNull() }
    val backend = backendOf(target)
    val probe = manifest["probe"].stringOrNull()
    val probeExecutable =
        probe in paths &&
            manifest
                .arr("files")
                .first { it.asObject()["path"].stringOrNull() == probe }
                .asObject()["executable"]
                .truthy()
    val complete =
        manifest["components"].truthy() && loadOrder.isNotEmpty() && loadOrder.toSet().size == loadOrder.size &&
            loadOrder.all { it in paths } && loadOrder.containsAll(requiredJniStack(target)) &&
            "backends/$backend/libtriton_$backend.so" in paths && probeExecutable
    if (!complete) fail("Incomplete native manifest")
}

/**
 * Embeds verified completed bundles under [output]/native for [mode]. Every input, including both halves of a
 * universal pair, is validated before the previous output is replaced. [development] only lifts the release gate.
 */
fun assemble(
    lockPath: Path,
    bundles: Path?,
    output: Path,
    mode: String,
    development: Boolean = false,
) {
    val lock = readLock(lockPath)
    val targets =
        when (mode) {
            "universal" -> PLATFORMS
            "none" -> emptyList()
            in PLATFORMS -> listOf(mode)
            else -> fail("Unknown distribution mode: $mode")
        }
    Files.createDirectories(output)
    val selected =
        targets.map { target ->
            val source = (bundles ?: fail("--bundles is required for mode $mode")).resolve(target)
            val manifest = verifyBundle(source, target, release = !development)
            val versions = listOf("version", "tritonVersion", "javacppVersion").map { manifest[it] }
            if (versions != listOf("bundleVersion", "tritonVersion", "javacppVersion").map { lock[it] }) {
                fail("Bundle shared JVM/JNI versions differ from lockfile")
            }
            source to target
        }
    val nativeOutput = output.resolve("native")
    // This command owns its generated output only.
    deleteTree(nativeOutput)
    selected.forEach { (source, target) -> copyTree(source, nativeOutput.resolve(target)) }
}
