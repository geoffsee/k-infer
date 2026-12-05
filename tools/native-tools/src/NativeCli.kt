package org.gsio.kinfer.nativetools

import java.io.IOException
import java.io.PrintStream
import java.nio.file.Path

private val COMMANDS = listOf("build", "package", "assemble", "acquire", "audit", "devlock")
private val VALUED =
    listOf("--repo", "--lock", "--inputs", "--output", "--build-output", "--bundles", "--target", "--mode", "--audit-path")
        .associateWith { it }
private val FLAGS = setOf("--development", "--allow-download")
private const val USAGE_ERROR = 2

const val NATIVE_USAGE =
    "usage: native {build,package,assemble,acquire,audit,devlock} --output OUTPUT [--repo REPO] [--lock LOCK] " +
        "[--inputs INPUTS] [--build-output BUILD_OUTPUT] [--bundles BUNDLES] " +
        "[--target {macos-arm64-metal,linux-arm64-cuda-sm121}] " +
        "[--mode {macos-arm64-metal,linux-arm64-cuda-sm121,universal,none}] [--development] [--allow-download] " +
        "[--audit-path AUDIT_PATH]..."

/** Locked native compilation, closure packaging, audit, and offline assembly. Returns a process exit status. */
fun runNativeCli(
    args: List<String>,
    defaultRepo: Path,
    host: NativeHost = NativeHost(),
    err: PrintStream = System.err,
): Int {
    val line =
        try {
            parseNative(args)
        } catch (error: UsageException) {
            err.println(NATIVE_USAGE)
            err.println("error: ${error.message}")
            return USAGE_ERROR
        }
    return try {
        dispatch(line, defaultRepo, host)
        0
    } catch (error: IOException) {
        err.println("Native bundle: $error")
        1
    } catch (error: IllegalArgumentException) {
        err.println("Native bundle: ${error.message}")
        1
    }
}

private fun usage(
    valid: Boolean,
    message: () -> String,
) {
    if (!valid) throw UsageException(message())
}

private fun parseNative(args: List<String>): CommandLine {
    val line = CommandLine.parse(args, VALUED, FLAGS)
    usage(line.positional.size == 1) { "expected exactly one command" }
    usage(line.positional.single() in COMMANDS) { "invalid command: ${line.positional.single()}" }
    usage(line.value("--output") != null) { "the following arguments are required: --output" }
    usage(line.value("--target").let { it == null || it in PLATFORMS }) { "invalid target: ${line.value("--target")}" }
    usage(line.value("--mode").let { it == null || it in ASSEMBLY_MODES }) { "invalid mode: ${line.value("--mode")}" }
    return line
}

private fun CommandLine.path(name: String) = value(name)?.let { Path.of(it).toAbsolutePath() }

private fun CommandLine.required(name: String) = path(name) ?: throw UsageException("$name is required for ${positional.single()}")

private fun dispatch(
    line: CommandLine,
    defaultRepo: Path,
    host: NativeHost,
) {
    val repo = line.path("--repo") ?: defaultRepo
    val lock = line.path("--lock") ?: repo.resolve("native/dependencies.lock.json")
    val output = line.required("--output")
    val target = line.value("--target") ?: MACOS_METAL

    fun job() = NativeJob(repo, lock, line.required("--inputs"), output, target)
    when (line.positional.single()) {
        "build" -> host.nativeBuild(job())
        "package" -> host.packageBundle(job(), line.required("--build-output"))
        "assemble" -> assemble(lock, line.path("--bundles"), output, line.value("--mode") ?: "none", line.flag("--development"))
        "acquire" -> acquire(lock, line.required("--inputs"), target, line.flag("--allow-download"))
        "devlock" -> host.devlock(repo, line.required("--inputs"), output, target)
        else -> host.audit(line.values("--audit-path").map { Path.of(it).toAbsolutePath() }, target, output)
    }
}
