package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.nio.file.Files
import java.nio.file.Path

private const val MAX_BUILD_JOBS = 16

data class HostPlatform(
    val os: String,
    val arch: String,
) {
    val target: String?
        get() =
            when {
                os.startsWith("Mac") -> MACOS_METAL
                os == "Linux" -> LINUX_CUDA
                else -> null
            }
    val arm64: Boolean get() = arch.lowercase() in setOf("arm64", "aarch64")

    companion object {
        fun current() = HostPlatform(System.getProperty("os.name"), System.getProperty("os.arch"))
    }
}

/** The repository, lock, explicit inputs root, output directory, and platform of one build or package step. */
data class NativeJob(
    val repo: Path,
    val lockPath: Path,
    val inputs: Path,
    val output: Path,
    val target: String,
)

/** Compiles the selected backend and probe from locked inputs and records build evidence. Never cross-compiles. */
fun NativeHost.nativeBuild(
    job: NativeJob,
    platform: HostPlatform = HostPlatform.current(),
) {
    val repo = job.repo
    val lockPath = job.lockPath
    val inputs = job.inputs
    val output = job.output
    val target = job.target
    checkTarget(target)
    val config = readLock(lockPath).obj("platforms").obj(target)
    if (platform.target != target || !platform.arm64) {
        fail("Native compilation must run on the matching Arm64 host; assembly never cross-compiles")
    }
    if (!config["sdk"].truthy() || !config["tools"].truthy()) {
        fail("Native build blocked: supply pinned sdk/treeSha256 and tool versions in the lockfile")
    }
    val sdkSpec = config.obj("sdk")
    val sdk = inputPath(inputs, sdkSpec["path"].stringOrNull())
    if (treeHash(sdk) != sdkSpec["treeSha256"].stringOrNull()) fail("SDK tree hash mismatch")
    val observed = LinkedHashMap<String, String>()
    for ((tool, expected) in config.obj("tools")) {
        val version = run(listOf(tool, "--version"))
        observed[tool] = version
        val required = expected.stringOrNull() ?: fail("Invalid tool version for $tool")
        if (required !in version) fail("Toolchain mismatch: $tool must contain $required")
    }
    Files.createDirectories(output)
    val build = output.resolve("cmake").toString()
    run(cmakeConfigure(job, config, sdk))
    run(listOf("cmake", "--build", build, "--parallel", minOf(Runtime.getRuntime().availableProcessors(), MAX_BUILD_JOBS).toString()))
    run(listOf("cmake", "--install", build))
    val evidence =
        JsonObject(
            linkedMapOf(
                "platform" to JsonPrimitive(target),
                "lockSha256" to JsonPrimitive(digest(lockPath)),
                "sourceSha256" to JsonPrimitive(treeHash(repo.resolve("kernels"))),
                "sdkTreeSha256" to JsonPrimitive(treeHash(sdk)),
                "tools" to JsonObject(observed.mapValues { JsonPrimitive(it.value) }),
            ),
        )
    output.resolve("build-evidence.json").writeJson(evidence)
}

private fun cmakeConfigure(
    job: NativeJob,
    config: JsonObject,
    sdk: Path,
): List<String> {
    val output = job.output
    val target = job.target
    val args =
        mutableListOf(
            "cmake",
            "-S",
            job.repo.resolve("kernels/triton-${backendOf(target)}-backend").toString(),
            "-B",
            output.resolve("cmake").toString(),
            "-DTRITON_HOME=$sdk",
            "-DCMAKE_INSTALL_PREFIX=${output.resolve("stage")}",
            "-DCMAKE_BUILD_TYPE=Release",
        )
    if (target == MACOS_METAL) {
        args += listOf("-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_OSX_DEPLOYMENT_TARGET=${config.str("minimumOs")}")
    } else {
        args += "-DCMAKE_CUDA_ARCHITECTURES=121"
        args += "-DK_INFER_LIBLLAMA=${if (config.includesLibllama()) "ON" else "OFF"}"

        // Image generation is optional and off unless the lock declares a pinned
        // stable-diffusion.cpp tree; the backend links it statically.
        if (config.includesSdcpp()) {
            args += "-DK_INFER_SDCPP=ON"
            args += "-DSD_CPP_ROOT=${inputPath(job.inputs, config.sdcppRoot()).toString()}"
        } else {
            args += "-DK_INFER_SDCPP=OFF"
        }
    }
    val prefixes = config.arr("cmakePrefixes").map { inputPath(job.inputs, it.stringOrNull()).toString() }
    if (prefixes.isNotEmpty()) args += "-DCMAKE_PREFIX_PATH=${prefixes.joinToString(";")}"
    return args
}
