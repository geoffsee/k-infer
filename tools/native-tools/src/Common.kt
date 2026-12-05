package org.gsio.kinfer.nativetools

const val MACOS_METAL = "macos-arm64-metal"
const val LINUX_CUDA = "linux-arm64-cuda-sm121"
val PLATFORMS = listOf(MACOS_METAL, LINUX_CUDA)
val ASSEMBLY_MODES = PLATFORMS + listOf("universal", "none")

/** Upper bound for any single native input, bundle file, and whole bundle. */
const val LIMIT: Long = 2L * 1024 * 1024 * 1024
internal const val MAX_BUNDLE_FILES = 4096
internal const val MAX_MANIFEST_BYTES = 1024 * 1024
internal val SHA256 = Regex("[0-9a-f]{64}")

class NativeBundleException(
    message: String,
) : IllegalArgumentException(message)

internal fun fail(message: String): Nothing = throw NativeBundleException(message)

internal fun checkTarget(target: String) {
    if (target !in PLATFORMS) fail("Unknown native target: $target")
}

internal fun backendOf(target: String) = if (target == MACOS_METAL) "metal" else "cuda"

internal fun librarySuffix(target: String) = if (target == MACOS_METAL) "dylib" else "so"

/** The JNI stack every bundle must ship, in dependency-first order. */
internal fun requiredJniStack(target: String): List<String> {
    val suffix = librarySuffix(target)
    return listOf("lib/libjnijavacpp.$suffix", "lib/libtritonserver.$suffix", "lib/libjnitritonserver.$suffix")
}

/** The final non-empty path component, ignoring trailing slashes. */
internal fun baseName(value: String) = value.trimEnd('/').substringAfterLast('/')
