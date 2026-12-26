package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.nio.file.Files
import java.nio.file.Path

private val CELLAR = Regex("^(/opt/homebrew/Cellar/([^/]+)/([^/]+))/")
private val NOTICE = Regex("licen|copying|notice", RegexOption.IGNORE_CASE)

private fun license(
    path: JsonElement,
    destination: JsonElement,
    sha256: String,
) = JsonObject(linkedMapOf("path" to path, "destination" to destination, "sha256" to JsonPrimitive(sha256)))

private fun artifact(
    fields: Map<String, JsonElement>,
    licenses: List<JsonObject>,
) = JsonObject(fields + ("licenses" to JsonArray(licenses)))

/**
 * Generates an unapproved development lock from explicitly supplied local inputs. Observes the actual dependency
 * closure, ABI baselines, and license files. Never marks anything release-approved or rewrites the release lock.
 */
fun NativeHost.devlock(
    repo: Path,
    inputs: Path,
    output: Path,
    target: String,
) {
    checkTarget(target)
    val config = readJsonObject(inputs.resolve("devlock-inputs.json"))
    val artifacts =
        config
            .arr("artifacts")
            .map { declaredArtifact(inputs, it.asObject("artifact")) }
            .filterNot { hostProvidedArtifact(it, target) }
            .toMutableList()
    // Explicitly declared search directories for @rpath/$ORIGIN-style references. No implicit search.
    val search = config.arr("searchDirs").map { inputPath(inputs, it.stringOrNull()) }
    val baseline = walkDevelopmentClosure(inputs, target, search, artifacts)
    val lock = readLock(repo.resolve("native/dependencies.lock.json")).toMutableMap()
    lock["approved"] = JsonPrimitive(false)
    val platforms = lock.getValue("platforms").asObject("platforms").toMutableMap()
    PLATFORMS.forEach { platforms[it] = platforms.getValue(it).asObject(it).with("artifacts" to JsonArray(emptyList())) }
    val platformConfig = platforms.getValue(target).asObject(target).toMutableMap()
    platformConfig["sdk"] =
        JsonObject(
            linkedMapOf(
                "path" to config.req("sdk"),
                "treeSha256" to JsonPrimitive(treeHash(inputPath(inputs, config["sdk"].stringOrNull()))),
            ),
        )
    platformConfig["tools"] = config.req("tools")
    platformConfig["cmakePrefixes"] = config["cmakePrefixes"] ?: JsonArray(emptyList())
    platformConfig["artifacts"] = JsonArray(artifacts)
    platformConfig["runtimeLoaded"] = config["runtimeLoaded"] ?: JsonArray(emptyList())
    platformConfig["minimumOs"] = JsonPrimitive(baseline)
    platformConfig["releaseApproved"] = JsonPrimitive(false)
    val note = "Development inputs only: observed ABI baseline $baseline from local build machine artifacts"
    platformConfig["blockers"] = JsonArray(platformConfig.getValue("blockers") as JsonArray + JsonPrimitive(note))
    platforms[target] = JsonObject(platformConfig)
    lock["platforms"] = JsonObject(platforms)
    output.writeJson(JsonObject(lock))
}

private fun declaredArtifact(
    inputs: Path,
    item: JsonObject,
): JsonObject {
    val path = inputPath(inputs, item["path"].stringOrNull())
    val fields =
        linkedMapOf(
            "component" to item.req("component"),
            "version" to item.req("version"),
            "provenance" to item.req("provenance"),
            "path" to item.req("path"),
            "destination" to item.req("destination"),
            "sha256" to JsonPrimitive(digest(path)),
        )
    item["entry"]?.takeIf { it.truthy() }?.let { entry ->
        fields["entry"] = entry
        openZip(path).use { archive ->
            val info = archive.getEntry(entry.stringOrNull()) ?: fail("Missing jar entry: ${entry.stringOrNull()}")
            if (info.size > LIMIT) fail("Oversized jar entry")
        }
    }
    val licenses =
        item.arr("licenses").map {
            val notice = it.asObject("license")
            license(notice.req("path"), notice.req("destination"), digest(inputPath(inputs, notice["path"].stringOrNull())))
        }
    return artifact(fields, licenses)
}

/** Walks the closure of every supplied library, adding each non-external dependency; returns the ABI baseline. */
private fun NativeHost.walkDevelopmentClosure(
    inputs: Path,
    target: String,
    search: List<Path>,
    artifacts: MutableList<JsonObject>,
): String {
    val temporary = Files.createTempDirectory("native-devlock-")
    try {
        val staged = LinkedHashMap<String, Path>()
        val pending = ArrayDeque<Path>()

        fun stage(
            spec: JsonObject,
            name: String,
        ) {
            val path = temporary.resolve(name)
            copyArtifact(spec, inputs, path)
            staged[name] = path
            pending.addLast(path)
        }
        artifacts.toList().forEach { stage(it, it.str("destination").split("/").last()) }
        var baseline = "0.0"
        while (pending.isNotEmpty()) {
            val current = pending.removeLast()
            val info = inspect(current, target)
            baseline = maxVersion(listOf(baseline, info.baseline))
            val discovered = info.dependencies.filter { !external(it, target) && baseName(it) !in staged }.distinctBy(::baseName)
            for (dependency in discovered) {
                val spec = discoveredArtifact(inputs, resolveDevelopment(dependency, current.fileName.toString(), search), dependency)
                artifacts += spec
                stage(spec, baseName(dependency))
            }
        }
        return baseline
    } finally {
        deleteTree(temporary)
    }
}

private fun resolveDevelopment(
    dependency: String,
    referrer: String,
    search: List<Path>,
): Path {
    val candidate = Path.of(dependency)
    if (candidate.isAbsolute && Files.exists(candidate)) return candidate
    return search.map { it.resolve(baseName(dependency)) }.firstOrNull(Files::isRegularFile)
        ?: fail("Cannot resolve development dependency $dependency of $referrer; add its directory to searchDirs")
}

private fun discoveredArtifact(
    inputs: Path,
    source: Path,
    dependency: String,
): JsonObject {
    val name = baseName(dependency)
    val real = source.toRealPath()
    val cellar = CELLAR.find(real.toString())?.destructured
    val notices =
        cellar
            ?.let { (prefix, formula) ->
                Files
                    .list(Path.of(prefix))
                    .use { it.toList() }
                    .sorted()
                    .filter { NOTICE.containsMatchIn(it.fileName.toString()) && Files.isRegularFile(it) }
                    .map { it to "licenses/$formula-${it.fileName}" }
            }.orEmpty()
    val (component, version, provenance) =
        cellar?.let { (prefix, formula, release) -> Triple(formula, release, "homebrew-cellar:$prefix") }
            ?: Triple(name, "unknown", "local-file:$real")
    if (notices.isEmpty()) fail("No license/notice evidence found for $dependency")
    val fields =
        linkedMapOf<String, JsonElement>(
            "component" to JsonPrimitive(component),
            "version" to JsonPrimitive(version),
            "provenance" to JsonPrimitive(provenance),
            "path" to JsonPrimitive(declare(inputs, source)),
            "destination" to JsonPrimitive("lib/$name"),
            "sha256" to JsonPrimitive(digest(source)),
        )
    return artifact(
        fields,
        notices.map { (path, destination) ->
            license(JsonPrimitive(declare(inputs, path)), JsonPrimitive(destination), digest(path))
        },
    )
}

/** Inputs below the inputs root are declared relative to it; anything else by its explicit absolute real path. */
private fun declare(
    inputs: Path,
    value: Path,
): String {
    val real = resolveLoose(value)
    val relative = resolveLoose(inputs).relativize(real).toString()
    return if (relative.startsWith("..")) real.toString() else relative
}
