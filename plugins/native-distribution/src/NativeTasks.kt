package org.gsio.kinfer.nativebuild

import org.jetbrains.amper.plugins.ExecutionAvoidance
import org.jetbrains.amper.plugins.Input
import org.jetbrains.amper.plugins.Output
import org.jetbrains.amper.plugins.TaskAction
import java.nio.file.Files
import java.nio.file.Path

private fun execute(
    moduleRoot: Path,
    pipeline: Path,
    lock: Path,
    command: String,
    args: List<String>,
) {
    val process =
        ProcessBuilder(
            listOf(
                "python3",
                pipeline.toString(),
                command,
                "--repo",
                moduleRoot.parent.toString(),
                "--lock",
                lock.toString(),
            ) + args,
        ).inheritIO().start()
    check(process.waitFor() == 0) { "Native $command failed. See the dependency/ABI/license diagnostics above." }
}

// Environment-supplied input paths and tool versions are verified by the lock on every invocation.
// The parameter list and names are the task's contract with plugin.yaml, which wires each @Input.
@Suppress("LongParameterList")
@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun nativeBuild(
    @Input moduleRoot: Path,
    // Declared so the kernel sources stay a tracked task input; the pipeline locates them itself.
    @Input @Suppress("UnusedParameter") sources: Path,
    @Input lock: Path,
    @Input pipeline: Path,
    @Output outputDir: Path,
    settings: Settings,
) {
    val inputs = System.getenv("K_INFER_NATIVE_INPUTS") ?: error("Set K_INFER_NATIVE_INPUTS to explicitly supplied pinned inputs")
    execute(
        moduleRoot,
        pipeline,
        lock,
        "build",
        listOf(
            "--inputs",
            Path.of(inputs).toAbsolutePath().toString(),
            "--target",
            System.getenv("K_INFER_NATIVE_TARGET") ?: settings.target,
            "--output",
            outputDir.toString(),
        ),
    )
}

// These task parameters are wired individually by plugin.yaml and cannot be grouped without changing it.
@Suppress("LongParameterList")
@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun dependencyPackage(
    @Input moduleRoot: Path,
    @Input lock: Path,
    @Input pipeline: Path,
    @Input buildOutput: Path,
    @Output outputDir: Path,
    settings: Settings,
) {
    val inputs = System.getenv("K_INFER_NATIVE_INPUTS") ?: error("Set K_INFER_NATIVE_INPUTS")
    execute(
        moduleRoot,
        pipeline,
        lock,
        "package",
        listOf(
            "--inputs",
            Path.of(inputs).toAbsolutePath().toString(),
            "--target",
            System.getenv("K_INFER_NATIVE_TARGET") ?: settings.target,
            "--build-output",
            buildOutput.toString(),
            "--output",
            outputDir.toString(),
        ),
    )
}

// Deliberately not connected to native-build: universal assembly reuses completed packs.
@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun distributionAssembly(
    @Input moduleRoot: Path,
    @Input lock: Path,
    @Input pipeline: Path,
    @Output outputDir: Path,
    settings: Settings,
) {
    val mode = System.getenv("K_INFER_NATIVE_MODE") ?: settings.mode
    val native = outputDir.resolve("native")
    if (mode == "none") {
        // Echo/cloud-only builds embed nothing and need no native tooling.
        if (Files.exists(native)) {
            native.toFile().deleteRecursively()
        }
        return
    }
    val bundles =
        Path.of(System.getenv("K_INFER_NATIVE_BUNDLES") ?: settings.bundles).let {
            if (it.isAbsolute) it else moduleRoot.resolve(it).normalize()
        }
    // Unapproved (audited development) bundles are embedded only on explicit request.
    val development = if (System.getenv("K_INFER_NATIVE_DEVELOPMENT") == "true") listOf("--development") else emptyList()
    execute(
        moduleRoot,
        pipeline,
        lock,
        "assemble",
        listOf(
            "--bundles",
            bundles.toString(),
            "--mode",
            mode,
            "--output",
            outputDir.toString(),
        ) + development,
    )
}
