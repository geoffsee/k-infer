package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonObject
import java.nio.file.Path

private val LOCK_VERSION = Regex("[A-Za-z0-9._-]+")

// Narrow allowlist of macOS-provided libraries that ship in the OS dyld shared cache.
private val MAC_EXTERNAL =
    setOf(
        "/usr/lib/libSystem.B.dylib",
        "/usr/lib/libc++.1.dylib",
        "/usr/lib/libobjc.A.dylib",
        "/usr/lib/libc++abi.dylib",
        "/usr/lib/libz.1.dylib",
    )
private val MAC_FRAMEWORKS = setOf("Metal", "Foundation", "CoreFoundation", "CoreGraphics", "ImageIO", "UniformTypeIdentifiers")
private val LINUX_EXTERNAL =
    setOf(
        "libc.so.6",
        "libm.so.6",
        "libdl.so.2",
        "libpthread.so.0",
        "librt.so.1",
        "ld-linux-aarch64.so.1",
        "libcuda.so.1",
        "libstdc++.so.6",
        "libgcc_s.so.1",
        "libnuma.so.1",
        "libcudart.so.13",
    )

fun readLock(path: Path): JsonObject {
    val lock = readJsonObject(path)
    val platforms = lock["platforms"] as? JsonObject
    if (lock["schema"]?.toString() != "1" || platforms?.keys != PLATFORMS.toSet()) fail("Invalid native dependency lock")
    for (key in listOf("tritonVersion", "javacppVersion", "bundleVersion")) {
        val value = lock[key].stringOrNull()
        if (value.isNullOrEmpty() || !LOCK_VERSION.matches(value)) fail("Invalid $key")
    }
    return lock
}

/** Whether [name] is host-provided and therefore never bundled. */
fun external(
    name: String,
    target: String,
): Boolean =
    if (target == LINUX_CUDA) {
        // Match soname or absolute DT_NEEDED / lock path (e.g. /lib/aarch64-linux-gnu/libstdc++.so.6).
        baseName(name) in LINUX_EXTERNAL
    } else {
        name in MAC_EXTERNAL ||
            MAC_FRAMEWORKS.any { name == "/System/Library/Frameworks/$it.framework/Versions/A/$it" } ||
            MAC_FRAMEWORKS.any { name == "/System/Library/Frameworks/$it.framework/Versions/C/$it" }
    }

/**
 * True when a lock artifact names a Linux host library. Such entries must not be pin-verified or
 * copied into the bundle — an apt update of the live OS file would otherwise fail packaging.
 */
fun hostProvidedArtifact(
    spec: JsonObject,
    target: String,
): Boolean {
    if (target != LINUX_CUDA) return false
    val destination = spec["destination"].stringOrNull()
    val path = spec["path"].stringOrNull()
    return (destination != null && external(destination, target)) || (path != null && external(path, target))
}

/**
 * True when a license/notice input is an absolute Linux system path (typically under
 * `/usr/share/doc/...`). Apt can replace those files; pin-checking the live path fails after updates.
 * Relative notice copies under `--inputs` stay pinned. Host-library artifacts already drop their
 * notices via [hostProvidedArtifact]; this covers notices attached to still-bundled libraries.
 */
fun volatileSystemLicense(
    spec: JsonObject,
    target: String,
): Boolean = target == LINUX_CUDA && (spec["path"].stringOrNull()?.startsWith("/") == true)

/** Compares dotted numeric versions component by component; a longer version wins a shared prefix. */
fun compareVersions(
    a: String,
    b: String,
): Int {
    val left = a.split(".").map(String::toInt)
    val right = b.split(".").map(String::toInt)
    return left.zip(right).map { (l, r) -> l.compareTo(r) }.firstOrNull { it != 0 } ?: left.size.compareTo(right.size)
}

/** The first maximal version; ties keep the earliest value. */
internal fun maxVersion(values: List<String>): String = values.reduce { best, next -> if (compareVersions(next, best) > 0) next else best }

internal fun JsonObject.includesLibllama(): Boolean =
    arr("artifacts").any { it.asObject("artifact")["destination"].stringOrNull() == "lib/libllama.so.1" }

/**
 * True when the platform declares a stable-diffusion.cpp tree, which enables the `sdcpp` image backend.
 * Unlike libllama there is no shared library to ship: the backend links the engine statically, so the
 * lock only has to say where the pinned tree is unpacked.
 */
internal fun JsonObject.includesSdcpp(): Boolean = this["sdcppRoot"].stringOrNull().isNullOrEmpty().not()

/** The pinned stable-diffusion.cpp tree, relative to the platform's unpacked inputs. */
internal fun JsonObject.sdcppRoot(): String = str("sdcppRoot")
