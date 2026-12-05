package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit

private const val COMMAND_TIMEOUT_SECONDS = 600L

private val MACH_DEPENDENCY = Regex("""\n\s+(.+?) \(compatibility version""")
private val MACH_ID = Regex("""cmd LC_ID_DYLIB.*?\n\s+name (.*?) \(offset""", RegexOption.DOT_MATCHES_ALL)
private val MACH_RPATH = Regex("""cmd LC_RPATH.*?\n\s+path (.*?) \(offset""", RegexOption.DOT_MATCHES_ALL)
private val MACH_MINOS = Regex("""\bminos ([0-9.]+)""")
private val MACH_VERSION_MIN = Regex("""cmd LC_VERSION_MIN_MACOSX.*?\n\s+version ([0-9.]+)""", RegexOption.DOT_MATCHES_ALL)
private val ELF_NEEDED = Regex("""\(NEEDED\).*?\[(.*?)\]""")
private val ELF_RPATH = Regex("""\((?:RUNPATH|RPATH)\).*?\[(.*?)\]""")
private val ELF_GLIBC = Regex("""\bGLIBC_([0-9.]+)""")
private val ELF_CXX = Regex("""\b(?:GLIBCXX|CXXABI)_[0-9.]+""")

data class BinaryInfo(
    val dependencies: List<String> = emptyList(),
    val rpaths: List<String> = emptyList(),
    val ids: List<String> = emptyList(),
    val baseline: String = "0.0",
    val symbolVersions: List<String>? = null,
) {
    fun toJson(): JsonObject {
        fun strings(values: List<String>) = JsonArray(values.map(::JsonPrimitive))
        val fields =
            linkedMapOf(
                "dependencies" to strings(dependencies),
                "rpaths" to strings(rpaths),
                "ids" to strings(ids),
                "baseline" to JsonPrimitive(baseline),
            )
        symbolVersions?.let { fields["symbolVersions"] = strings(it) }
        return JsonObject(fields)
    }
}

/** Runs a command and returns its stdout; a nonzero exit fails with stderr and stdout. */
fun runProcess(args: List<String>): String {
    val stdout = Files.createTempFile("native-command-", ".out")
    val stderr = Files.createTempFile("native-command-", ".err")
    try {
        val process =
            ProcessBuilder(args)
                .redirectOutput(stdout.toFile())
                .redirectError(stderr.toFile())
                .start()
        if (!process.waitFor(COMMAND_TIMEOUT_SECONDS, TimeUnit.SECONDS)) {
            process.destroyForcibly()
            fail("Command timed out: ${args[0]}")
        }
        val output = Files.readString(stdout)
        if (process.exitValue() != 0) fail("Command failed: ${args[0]}\n${Files.readString(stderr)}\n$output")
        return output
    } finally {
        Files.deleteIfExists(stdout)
        Files.deleteIfExists(stderr)
    }
}

fun inspectBinary(
    path: Path,
    target: String,
    run: (List<String>) -> String,
): BinaryInfo = if (target == MACOS_METAL) inspectMachO(path.toString(), run) else inspectElf(path.toString(), run)

private fun Regex.groups(text: String) = findAll(text).map { it.groupValues[1] }.toList()

private fun inspectMachO(
    path: String,
    run: (List<String>) -> String,
): BinaryInfo {
    val headers = run(listOf("otool", "-hv", path))
    if ("ARM64" !in headers || "X86_64" in headers) fail("Wrong Mach-O architecture: $path")
    val commands = run(listOf("otool", "-l", path))
    val ids = MACH_ID.groups(commands)
    val dependencies = MACH_DEPENDENCY.groups(run(listOf("otool", "-L", path))).filter { it !in ids }
    val baselines = MACH_MINOS.groups(commands) + MACH_VERSION_MIN.groups(commands)
    if (baselines.isEmpty()) fail("Missing macOS deployment target: $path")
    return BinaryInfo(dependencies, MACH_RPATH.groups(commands), ids, maxVersion(baselines))
}

private fun inspectElf(
    path: String,
    run: (List<String>) -> String,
): BinaryInfo {
    val header = run(listOf("readelf", "-h", path))
    if ("AArch64" !in header || "ELF64" !in header) fail("Wrong ELF architecture: $path")
    val dynamic = run(listOf("readelf", "-d", path))
    val symbols = run(listOf("readelf", "--version-info", path))
    val glibc = ELF_GLIBC.groups(symbols)
    return BinaryInfo(
        dependencies = ELF_NEEDED.groups(dynamic),
        rpaths = ELF_RPATH.groups(dynamic),
        baseline = if (glibc.isEmpty()) "0.0" else maxVersion(glibc),
        symbolVersions =
            ELF_CXX
                .findAll(symbols)
                .map { it.value }
                .toSortedSet()
                .toList(),
    )
}

fun checkAbi(
    info: BinaryInfo,
    baseline: String,
    path: Path,
) {
    if (compareVersions(info.baseline, baseline) > 0) fail("ABI baseline exceeded by $path: ${info.baseline} > $baseline")
}
