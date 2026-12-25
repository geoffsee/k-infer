package org.gsio.kkt

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.exists
import kotlin.io.path.isRegularFile

/** `./kotlin run -m server` in the checkout at [root]. */
internal fun checkoutServerProcess(root: Path?): ProcessBuilder {
    checkNotNull(root) {
        "Couldn't find the project root (project.yaml + kotlin wrapper). " +
            "Start the server manually with `./kotlin run -m server`."
    }
    val windows = System.getProperty("os.name").orEmpty().startsWith("Windows", ignoreCase = true)
    val wrapper = root.resolve(if (windows) "kotlin.bat" else "kotlin")
    require(wrapper.exists()) { "Missing Kotlin Toolchain wrapper at $wrapper" }

    val command =
        buildList {
            if (windows) {
                add("cmd.exe")
                add("/c")
            }
            add(wrapper.toAbsolutePath().toString())
            add("run")
            add("-m")
            add("server")
        }
    return serverProcess(command, root)
}

/** The jar shipped in the app, with its native sidecar when one was packaged. */
internal fun bundledServerProcess(server: BundledServer): ProcessBuilder {
    Files.createDirectories(server.dataDir)
    val command = listOf(server.java.toString(), "-jar", server.jar.toString())
    val builder = serverProcess(command, server.dataDir)
    val sidecar = server.jar.resolveSibling("native").resolve("macos-arm64-metal")
    val env = builder.environment()
    if (sidecar.resolve("manifest.json").isRegularFile() && "TRITON_HOME" !in env) {
        env.putIfAbsent("TRITON_RUNTIME_DIR", sidecar.toString())
    }
    return builder
}

private fun serverProcess(
    command: List<String>,
    directory: Path,
): ProcessBuilder {
    val builder = ProcessBuilder(command).directory(directory.toFile()).redirectErrorStream(true)
    ServerBootstrap.loadDotEnv(directory.resolve(".env.secrets"), builder.environment())
    return builder
}
