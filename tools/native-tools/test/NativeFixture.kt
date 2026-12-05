package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.createTempDirectory

internal const val BUNDLE_VERSION = "0.1.0"
internal const val TRITON_VERSION = "2.71.0-1.5.15-LOCAL"
internal const val JAVACPP_VERSION = "1.5.15-SNAPSHOT"

internal fun strings(vararg values: String) = JsonArray(values.map(::JsonPrimitive))

internal fun platformConfig(
    minimumOs: String,
    artifacts: JsonArray = JsonArray(emptyList()),
    extra: Map<String, JsonElement> = emptyMap(),
) = JsonObject(
    linkedMapOf<String, JsonElement>(
        "minimumOs" to JsonPrimitive(minimumOs),
        "minimumDriver" to JsonPrimitive(0),
        "gpu" to JsonPrimitive("gpu"),
        "releaseApproved" to JsonPrimitive(false),
        "sdk" to kotlinx.serialization.json.JsonNull,
        "tools" to JsonObject(emptyMap()),
        "cmakePrefixes" to JsonArray(emptyList()),
        "artifacts" to artifacts,
        "runtimeLoaded" to JsonArray(emptyList()),
        "blockers" to strings("existing blocker"),
    ) + extra,
)

internal fun lockJson(
    mac: JsonObject = platformConfig("14.0"),
    linux: JsonObject = platformConfig("2.39"),
) = buildJsonObject {
    put("schema", 1)
    put("bundleVersion", BUNDLE_VERSION)
    put("tritonVersion", TRITON_VERSION)
    put("javacppVersion", JAVACPP_VERSION)
    put("platforms", JsonObject(linkedMapOf(MACOS_METAL to mac, LINUX_CUDA to linux)))
}

/** A temporary directory that tests write fixtures into; delete it in an @AfterTest. */
internal open class NativeFixture {
    val root: Path = createTempDirectory("native-tools-test").toRealPath()
    val lockPath: Path = root.resolve("lock.json")

    init {
        writeLock()
    }

    fun writeLock(lock: JsonObject = lockJson()) {
        Files.writeString(lockPath, formatJson(lock))
    }

    fun write(
        relative: String,
        content: String = relative,
    ): Path {
        val path = root.resolve(relative)
        Files.createDirectories(path.parent)
        Files.writeString(path, content)
        return path
    }

    fun cleanup() {
        root.toFile().deleteRecursively()
    }

    /** A complete, hash-consistent bundle as packaging would produce it. */
    fun bundle(
        target: String = MACOS_METAL,
        approved: Boolean = false,
        customize: (MutableMap<String, JsonElement>) -> Unit = {},
    ): Path {
        val bundle = root.resolve("bundles").resolve(target)
        Files.createDirectories(bundle)
        val suffix = librarySuffix(target)
        val backend = backendOf(target)
        val paths =
            listOf(
                "lib/libjnijavacpp.$suffix",
                "lib/libtritonserver.$suffix",
                "lib/libjnitritonserver.$suffix",
                "backends/$backend/libtriton_$backend.so",
                "bin/k-infer-probe",
                "licenses/LICENSE",
            )
        val files =
            buildJsonArray {
                for (relative in paths) {
                    val path = bundle.resolve(relative)
                    Files.createDirectories(path.parent)
                    Files.writeString(path, relative)
                    add(
                        buildJsonObject {
                            put("path", relative)
                            put("sha256", digest(path))
                            put("size", Files.size(path))
                            put("executable", relative == "bin/k-infer-probe")
                        },
                    )
                }
            }
        val manifest =
            linkedMapOf<String, JsonElement>(
                "schema" to JsonPrimitive(1),
                "version" to JsonPrimitive(BUNDLE_VERSION),
                "platform" to JsonPrimitive(target),
                "tritonVersion" to JsonPrimitive(TRITON_VERSION),
                "javacppVersion" to JsonPrimitive(JAVACPP_VERSION),
                "releaseApproved" to JsonPrimitive(approved),
                "files" to files,
                "loadOrder" to JsonArray(paths.take(3).map(::JsonPrimitive)),
                "probe" to JsonPrimitive("bin/k-infer-probe"),
                "components" to
                    buildJsonArray {
                        add(
                            buildJsonObject {
                                put("name", "fixture")
                                put("version", "1")
                                put("provenance", "test")
                                put("licenses", strings("licenses/LICENSE"))
                            },
                        )
                    },
            )
        customize(manifest)
        writeManifest(bundle, manifest)
        return bundle
    }

    fun writeManifest(
        bundle: Path,
        manifest: Map<String, JsonElement>,
    ) {
        Files.writeString(bundle.resolve("manifest.json"), formatJson(JsonObject(manifest)))
    }
}
