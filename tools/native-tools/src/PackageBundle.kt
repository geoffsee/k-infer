package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.nio.file.attribute.PosixFilePermissions

private class PackContext(
    val bundle: Path,
    val inputs: Path,
    val target: String,
) {
    val components = mutableListOf<JsonObject>()
    val native = mutableListOf<Path>()
}

private fun component(
    name: JsonElement,
    version: JsonElement,
    provenance: JsonElement,
    licenses: List<String>,
) = JsonObject(
    linkedMapOf(
        "name" to name,
        "version" to version,
        "provenance" to provenance,
        "licenses" to JsonArray(licenses.map(::JsonPrimitive)),
    ),
)

/** Packages the compiled backend in [buildOutput] with its complete pinned dependency closure into <output>/<target>. */
fun NativeHost.packageBundle(
    job: NativeJob,
    buildOutput: Path,
) {
    val repo = job.repo
    val lockPath = job.lockPath
    val inputs = job.inputs
    val output = job.output
    val target = job.target
    checkTarget(target)
    val lock = readLock(lockPath)
    val config = lock.obj("platforms").obj(target)
    val evidencePath = buildOutput.resolve("build-evidence.json")
    val evidence = readJsonObject(evidencePath)
    if (evidence["lockSha256"].stringOrNull() != digest(lockPath) || evidence["platform"].stringOrNull() != target) {
        fail("Native compilation and dependency lock mismatch")
    }
    if (!config["artifacts"].truthy()) fail("Packaging blocked: no pinned dependency closure or redistribution evidence")
    Files.createDirectories(output)
    val bundle = Files.createTempDirectory(output, ".pack-")
    try {
        val context = PackContext(bundle, inputs, target)
        copyArtifacts(context, config.arr("artifacts"))
        copyFirstParty(context, repo, buildOutput, evidencePath, config)
        context.components +=
            component(
                JsonPrimitive("k-infer-backend"),
                lock.req("bundleVersion"),
                JsonPrimitive("source-sha256:" + evidence["sourceSha256"].stringOrNull()),
                listOf("licenses/k-infer-LICENSE"),
            )
        val loadOrder = relocateClosure(context, config)
        writeManifest(context, lock, config, loadOrder)
        val final = output.resolve(target)
        if (Files.exists(final)) fail("Bundle already exists: $final; use a new output directory")
        Files.move(bundle, final)
    } finally {
        deleteTree(bundle)
    }
}

private fun copyArtifacts(
    context: PackContext,
    artifacts: JsonArray,
) {
    val used = mutableSetOf<String>()
    for (element in artifacts) {
        val spec = element.asObject("artifact")
        // Stale development locks may still list host libs; skip them instead of hashing the live OS file.
        if (hostProvidedArtifact(spec, context.target)) continue
        val destination = spec.str("destination")
        if (!used.add(destination)) fail("Duplicate artifact destination: $destination")
        if (!spec["version"].truthy() || !spec["provenance"].truthy() || !spec["licenses"].truthy()) {
            fail("Missing redistribution evidence: $destination")
        }
        val path = context.bundle.resolve(safePath(destination))
        copyArtifact(spec, context.inputs, path)
        val licenses = spec.arr("licenses").map { copyLicense(context, it.asObject("license")) }
        context.components += component(spec.req("component"), spec.req("version"), spec.req("provenance"), licenses)
        if (destination.startsWith("lib/")) context.native.add(path)
    }
}

private fun copyLicense(
    context: PackContext,
    notice: JsonObject,
): String {
    val name = notice.str("destination")
    if (!name.startsWith("licenses/")) fail("License files must live under licenses/")
    val destination = context.bundle.resolve(safePath(name))
    val verify = !volatileSystemLicense(notice, context.target)
    if (!Files.exists(destination)) {
        copyArtifact(notice, context.inputs, destination, verify = verify)
    } else if (verify && digest(destination) != notice["sha256"].stringOrNull()) {
        fail("Conflicting license contents")
    } else if (!verify && digest(destination) != digest(inputPath(context.inputs, notice["path"].stringOrNull()))) {
        fail("Conflicting license contents")
    }
    return name
}

private fun copyFirstParty(
    context: PackContext,
    repo: Path,
    buildOutput: Path,
    evidencePath: Path,
    config: JsonObject,
) {
    val backend = backendOf(context.target)
    val paths = mutableListOf("backends/$backend/libtriton_$backend.so", "bin/k-infer-probe")
    if (context.target == LINUX_CUDA && config.includesLibllama()) paths += "backends/libllama/libtriton_libllama.so"
    // The sdcpp backend carries stable-diffusion.cpp and ggml inside its own .so, so
    // nothing else has to ship beside it.
    if (context.target == LINUX_CUDA && config.includesSdcpp()) paths += "backends/sdcpp/libtriton_sdcpp.so"
    for (relative in paths) {
        val destination = context.bundle.resolve(relative)
        Files.createDirectories(destination.parent)
        Files.copy(buildOutput.resolve("stage").resolve(relative), destination, StandardCopyOption.REPLACE_EXISTING)
        context.native.add(destination)
    }
    Files.createDirectories(context.bundle.resolve("licenses"))
    Files.copy(repo.resolve("LICENSE"), context.bundle.resolve("licenses/k-infer-LICENSE"), StandardCopyOption.REPLACE_EXISTING)
    Files.copy(evidencePath, context.bundle.resolve("build-evidence.json"), StandardCopyOption.REPLACE_EXISTING)
}

/** Relocates every shipped binary and returns the dependency-first load order. */
private fun NativeHost.relocateClosure(
    context: PackContext,
    config: JsonObject,
): List<Path> {
    val target = context.target
    val baseline = config.str("minimumOs")
    val closure = closure(context.native, target, baseline)
    val runtimeLoaded = config.arr("runtimeLoaded").map { it.stringOrNull() ?: fail("Invalid runtimeLoaded entry") }
    runtimeLoaded.firstOrNull { !external(it, target) && it !in closure.shipped }?.let {
        fail("Unresolved runtime-loaded dependency: $it")
    }
    closure.infos.forEach { (path, info) -> relocate(path, target, info, closure.shipped) }
    validateRelocated(context.native, target, baseline)
    // Dependency-first loading; JNI support is loaded before Triton callbacks can initialize.
    val required = requiredJniStack(target)
    required.firstOrNull { !Files.isRegularFile(context.bundle.resolve(it)) }?.let { fail("Missing required JNI stack: $it") }
    val ordered = mutableListOf<Path>()
    val visiting = mutableSetOf<Path>()

    fun visit(path: Path) {
        if (path in ordered) return
        if (!visiting.add(path)) fail("Cyclic native load closure: $path")
        val info = closure.infos[path] ?: fail("Uninspected native library: $path")
        info.dependencies.filterNot { external(it, target) }.forEach { visit(closure.shipped.getValue(baseName(it))) }
        visiting.remove(path)
        ordered.add(path)
    }
    required.forEach { visit(context.bundle.resolve(it)) }
    runtimeLoaded.mapNotNull { closure.shipped[it] }.filter { it.parent.fileName.toString() == "lib" }.forEach(::visit)
    return ordered
}

private fun writeManifest(
    context: PackContext,
    lock: JsonObject,
    config: JsonObject,
    loadOrder: List<Path>,
) {
    val bundle = context.bundle
    val entries =
        walkSorted(bundle).filter(Files::isRegularFile).map { path ->
            val executable = path.fileName.toString() == "k-infer-probe"
            Files.setPosixFilePermissions(path, PosixFilePermissions.fromString(if (executable) "rwx------" else "rw-------"))
            JsonObject(
                linkedMapOf(
                    "path" to JsonPrimitive(path.posixRelativeTo(bundle)),
                    "sha256" to JsonPrimitive(digest(path)),
                    "size" to JsonPrimitive(Files.size(path)),
                    "executable" to JsonPrimitive(executable),
                ),
            )
        }
    val manifest =
        JsonObject(
            mapOf(
                "schema" to JsonPrimitive(1),
                "version" to lock.req("bundleVersion"),
                "platform" to JsonPrimitive(context.target),
                "minimumOs" to config.req("minimumOs"),
                "minimumDriver" to config.req("minimumDriver"),
                "gpu" to config.req("gpu"),
                "tritonVersion" to lock.req("tritonVersion"),
                "javacppVersion" to lock.req("javacppVersion"),
                "files" to JsonArray(entries),
                "components" to JsonArray(context.components),
                "loadOrder" to JsonArray(loadOrder.map { JsonPrimitive(it.posixRelativeTo(bundle)) }),
                "probe" to JsonPrimitive("bin/k-infer-probe"),
                "releaseApproved" to config.req("releaseApproved"),
            ),
        )
    bundle.resolve("manifest.json").writeJson(manifest, sortKeys = true)
}
