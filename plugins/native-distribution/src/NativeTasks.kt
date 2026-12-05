package org.gsio.kinfer.nativebuild

import org.gsio.kinfer.nativetools.NativeHost
import org.gsio.kinfer.nativetools.NativeJob
import org.gsio.kinfer.nativetools.assemble
import org.gsio.kinfer.nativetools.nativeBuild
import org.gsio.kinfer.nativetools.packageBundle
import org.jetbrains.amper.plugins.ExecutionAvoidance
import org.jetbrains.amper.plugins.Input
import org.jetbrains.amper.plugins.Output
import org.jetbrains.amper.plugins.TaskAction
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path

/** Assembly entry point of the native-tools library: lock, bundle root, output, mode, development. */
internal typealias Assembler = (Path, Path, Path, String, Boolean) -> Unit

private fun nativeStep(
    command: String,
    action: () -> Unit,
) {
    try {
        action()
    } catch (error: IOException) {
        throw IllegalStateException("Native $command failed: $error. See the dependency/ABI/license diagnostics above.", error)
    } catch (error: IllegalArgumentException) {
        throw IllegalStateException("Native $command failed: ${error.message}. See the dependency/ABI/license diagnostics above.", error)
    }
}

private fun job(
    moduleRoot: Path,
    lock: Path,
    outputDir: Path,
    settings: Settings,
    env: (String) -> String?,
): NativeJob {
    val inputs = env("K_INFER_NATIVE_INPUTS") ?: error("Set K_INFER_NATIVE_INPUTS to explicitly supplied pinned inputs")
    val target = env("K_INFER_NATIVE_TARGET") ?: settings.target
    return NativeJob(moduleRoot.parent, lock, Path.of(inputs).toAbsolutePath(), outputDir, target)
}

// Environment-supplied input paths and tool versions are verified by the lock on every invocation.
// The parameter names are the task's contract with plugin.yaml, which wires each @Input.
@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun nativeBuild(
    @Input moduleRoot: Path,
    // Declared so the kernel sources stay a tracked task input; the pipeline locates them itself.
    @Input @Suppress("UnusedParameter") sources: Path,
    @Input lock: Path,
    @Output outputDir: Path,
    settings: Settings,
) {
    val job = job(moduleRoot, lock, outputDir, settings, System::getenv)
    nativeStep("build") { NativeHost().nativeBuild(job) }
}

@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun dependencyPackage(
    @Input moduleRoot: Path,
    @Input lock: Path,
    @Input buildOutput: Path,
    @Output outputDir: Path,
    settings: Settings,
) {
    val job = job(moduleRoot, lock, outputDir, settings, System::getenv)
    nativeStep("package") { NativeHost().packageBundle(job, buildOutput) }
}

// Deliberately not connected to native-build: universal assembly reuses completed packs.
@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun distributionAssembly(
    @Input moduleRoot: Path,
    @Input lock: Path,
    @Output outputDir: Path,
    settings: Settings,
) {
    assembleDistribution(moduleRoot, lock, outputDir, settings)
}

@Suppress("LongParameterList") // The last two parameters are injectable test seams.
internal fun assembleDistribution(
    moduleRoot: Path,
    lock: Path,
    outputDir: Path,
    settings: Settings,
    env: (String) -> String? = System::getenv,
    assembler: Assembler = ::assemble,
) {
    val mode = env("K_INFER_NATIVE_MODE") ?: settings.mode
    val native = outputDir.resolve("native")
    if (mode == "none") {
        // Echo/cloud-only builds embed nothing and need no native tooling.
        if (Files.exists(native)) {
            native.toFile().deleteRecursively()
        }
        return
    }
    val bundles =
        Path.of(env("K_INFER_NATIVE_BUNDLES") ?: settings.bundles).let {
            if (it.isAbsolute) it else moduleRoot.resolve(it).normalize()
        }
    // Unapproved (audited development) bundles are embedded only on explicit request.
    val development = env("K_INFER_NATIVE_DEVELOPMENT") == "true"
    nativeStep("assemble") { assembler(lock, bundles, outputDir, mode, development) }
}
