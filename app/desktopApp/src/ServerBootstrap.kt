package org.gsio.kkt

import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import java.util.concurrent.TimeUnit
import kotlin.io.path.exists
import kotlin.io.path.isRegularFile

/**
 * Ensures the chat server process is reachable, spawning `./kotlin run -m server` as a child
 * when nothing is already listening. Model-load waiting is handled by [ModelLoadGate].
 */
class ServerBootstrap(
    private val baseUrl: String = "http://localhost:8080",
    private val readyTimeout: Duration = Duration.ofMinutes(3),
) : AutoCloseable {
    private val http =
        HttpClient
            .newBuilder()
            .connectTimeout(Duration.ofSeconds(1))
            .build()

    private var child: Process? = null
    private var owned = false

    fun ensureRunning(onStatus: (String) -> Unit = {}) {
        onStatus("Checking $baseUrl/health…")
        if (isHealthy()) {
            onStatus("Chat server already running.")
            return
        }

        val root =
            findProjectRoot()
                ?: error(
                    "Couldn't find the project root (project.yaml + kotlin wrapper). " +
                        "Start the server manually with `./kotlin run -m server`.",
                )
        val wrapper = if (isWindows()) root.resolve("kotlin.bat") else root.resolve("kotlin")
        require(wrapper.exists()) { "Missing Kotlin Toolchain wrapper at $wrapper" }

        onStatus("Starting local chat server…")
        val command =
            buildList {
                if (isWindows()) {
                    add("cmd.exe")
                    add("/c")
                }
                add(wrapper.toAbsolutePath().toString())
                add("run")
                add("-m")
                add("server")
            }

        val builder =
            ProcessBuilder(command)
                .directory(root.toFile())
                .redirectErrorStream(true)

        loadDotEnv(root.resolve(".env.secrets"), builder.environment())

        val process = builder.start()
        child = process
        owned = true

        Thread(
            {
                process.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line -> println("[server] $line") }
                }
            },
            "server-stdout",
        ).apply { isDaemon = true }.start()

        val deadline = System.nanoTime() + readyTimeout.toNanos()
        while (System.nanoTime() < deadline) {
            if (!process.isAlive) {
                error("Server process exited before becoming ready (exit=${process.exitValue()})")
            }
            if (isHealthy()) {
                onStatus("Chat server is up.")
                return
            }
            onStatus("Waiting for server health…")
            Thread.sleep(400)
        }

        process.destroyForcibly()
        error("Timed out waiting for chat server at $baseUrl/health")
    }

    override fun close() {
        if (!owned) return
        val process = child ?: return
        owned = false
        process.destroy()
        if (!process.waitFor(5, TimeUnit.SECONDS)) {
            process.destroyForcibly()
        }
        child = null
    }

    private fun isHealthy(): Boolean =
        try {
            val request =
                HttpRequest
                    .newBuilder(URI.create("$baseUrl/health"))
                    .timeout(Duration.ofSeconds(2))
                    .GET()
                    .build()
            http.send(request, HttpResponse.BodyHandlers.discarding()).statusCode() in 200..299
        } catch (_: Exception) {
            false
        }

    companion object {
        internal fun findProjectRoot(start: Path = Path.of(System.getProperty("user.dir")).toAbsolutePath().normalize()): Path? {
            val envHome = System.getenv("K_INFER_HOME")?.takeIf { it.isNotBlank() }?.let { Path.of(it) }
            val seeds = listOfNotNull(envHome, start)
            for (seed in seeds) {
                var current: Path? = seed.toAbsolutePath().normalize()
                while (current != null) {
                    val hasProject = current.resolve("project.yaml").isRegularFile()
                    val hasWrapper = current.resolve("kotlin").exists() || current.resolve("kotlin.bat").exists()
                    if (hasProject && hasWrapper) return current
                    current = current.parent
                }
            }
            return null
        }

        internal fun loadDotEnv(
            file: Path,
            env: MutableMap<String, String>,
        ) {
            if (!file.isRegularFile()) return
            Files.readAllLines(file).forEach { raw ->
                val line = raw.trim()
                if (line.isEmpty() || line.startsWith("#")) return@forEach
                val idx = line.indexOf('=')
                if (idx <= 0) return@forEach
                val key = line.substring(0, idx).trim()
                var value = line.substring(idx + 1).trim()
                if (
                    (value.startsWith('"') && value.endsWith('"')) ||
                    (value.startsWith('\'') && value.endsWith('\''))
                ) {
                    value = value.substring(1, value.length - 1)
                }
                env.putIfAbsent(key, value)
            }
        }

        private fun isWindows(): Boolean = System.getProperty("os.name").orEmpty().startsWith("Windows", ignoreCase = true)
    }
}
