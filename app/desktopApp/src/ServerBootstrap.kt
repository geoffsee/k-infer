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
 * Ensures the chat server process is reachable. When nothing is listening it spawns a child: the
 * jar bundled in a packaged app, or `./kotlin run -m server` in a checkout. Only a child spawned
 * here is ever stopped. Model-load waiting is handled by [ModelLoadGate].
 */
class ServerBootstrap(
    private val baseUrl: String = "http://localhost:8080",
    private val readyTimeout: Duration = Duration.ofMinutes(READY_TIMEOUT_MINUTES),
    private val rootFinder: () -> Path? = { findProjectRoot() },
    private val startProcess: (ProcessBuilder) -> Process = { it.start() },
    private val pause: (Long) -> Unit = { Thread.sleep(it) },
    private val bundle: BundledServer? = BundledServer.find(),
) : AutoCloseable {
    private val http =
        HttpClient
            .newBuilder()
            .connectTimeout(Duration.ofSeconds(1))
            .build()

    // Guards the fields below. startLock only serializes starts, so stop() can interrupt one.
    private val lock = Any()
    private val startLock = Any()
    private var child: Process? = null
    private var owned = false
    private var stops = 0
    private var closed = false

    /** True while a server spawned here has not been stopped. */
    val isOwned: Boolean get() = synchronized(lock) { owned }

    /** True when an owned server process exited on its own. */
    val hasCrashed: Boolean get() = synchronized(lock) { owned && child?.isAlive == false }

    /** True when an owned process is alive or any server answers at the base URL. */
    val isRunning: Boolean get() = synchronized(lock) { child?.isAlive == true } || isHealthy()

    fun start(onStatus: (String) -> Unit = {}) = ensureRunning(onStatus)

    fun restart(onStatus: (String) -> Unit = {}) {
        stop()
        ensureRunning(onStatus)
    }

    fun ensureRunning(onStatus: (String) -> Unit = {}) = synchronized(startLock) { startIfNeeded(onStatus) }

    private fun startIfNeeded(onStatus: (String) -> Unit) {
        val generation = synchronized(lock) { stops }
        onStatus("Checking $baseUrl/health…")
        if (isHealthy()) {
            onStatus("Chat server already running.")
            return
        }

        // A child that stopped answering is replaced, never duplicated.
        stopChild()
        val builder = bundle?.let(::bundledServerProcess) ?: checkoutServerProcess(rootFinder())
        onStatus("Starting local chat server…")
        val process = spawn(builder, generation)

        val output = StartupOutput(builder.environment())
        val reader =
            Thread(
                {
                    // Stopping the child closes the stream under the reader.
                    runCatching {
                        process.inputStream.bufferedReader().useLines { lines ->
                            lines.forEach { line ->
                                output.add(line)
                                println("[server] $line")
                            }
                        }
                    }
                },
                "server-stdout",
            ).apply { isDaemon = true }
        reader.start()

        awaitHealthy(process, generation, onStatus) {
            // The last lines can still be in the pipe when the process is already gone.
            reader.join(OUTPUT_DRAIN_MS)
            output.summary()
        }
    }

    private fun spawn(
        builder: ProcessBuilder,
        generation: Int,
    ): Process =
        synchronized(lock) {
            check(!closed && stops == generation) { CANCELLED }
            startProcess(builder).also {
                child = it
                owned = true
            }
        }

    private fun awaitHealthy(
        process: Process,
        generation: Int,
        onStatus: (String) -> Unit,
        failureOutput: () -> String,
    ) {
        val deadline = System.nanoTime() + readyTimeout.toNanos()
        while (System.nanoTime() < deadline) {
            check(synchronized(lock) { stops == generation }) { CANCELLED }
            if (!process.isAlive) exitedEarly(process.exitValue(), failureOutput())
            if (isHealthy()) {
                onStatus("Chat server is up.")
                return
            }
            onStatus("Waiting for server health…")
            pause(HEALTH_POLL_MS)
        }

        process.destroyForcibly()
        error("Timed out waiting for chat server at $baseUrl/health")
    }

    /** Stops the owned server and cancels a start in progress. Attached servers are left alone. */
    fun stop() {
        synchronized(lock) { stops++ }
        stopChild()
    }

    /** Stops for good: no further server is spawned. */
    override fun close() {
        synchronized(lock) { closed = true }
        stop()
    }

    private fun stopChild() {
        val process =
            synchronized(lock) {
                val running = child.takeIf { owned }
                owned = false
                child = null
                running
            } ?: return
        // ./kotlin runs the server in a grandchild JVM, which would otherwise keep the port.
        val descendants = runCatching { process.descendants().toList() }.getOrDefault(emptyList())
        process.destroy()
        descendants.forEach { it.destroy() }
        if (!process.waitFor(STOP_TIMEOUT_SECONDS, TimeUnit.SECONDS)) {
            process.destroyForcibly()
        }
        descendants.forEach { handle ->
            runCatching { handle.onExit().get(STOP_TIMEOUT_SECONDS, TimeUnit.SECONDS) }
                .onFailure { handle.destroyForcibly() }
        }
    }

    private fun isHealthy(): Boolean =
        try {
            val request =
                HttpRequest
                    .newBuilder(URI.create("$baseUrl/health"))
                    .timeout(Duration.ofSeconds(2))
                    .GET()
                    .build()
            http.send(request, HttpResponse.BodyHandlers.discarding()).statusCode() in HTTP_SUCCESS_MIN..HTTP_SUCCESS_MAX
        } catch (_: Exception) {
            false
        }

    companion object {
        internal fun findProjectRoot(
            start: Path = Path.of(System.getProperty("user.dir")).toAbsolutePath().normalize(),
            home: String? = System.getenv("K_INFER_HOME"),
        ): Path? {
            val envHome = home?.takeIf { it.isNotBlank() }?.let { Path.of(it) }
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
                if (isQuoted(value)) {
                    value = value.substring(1, value.length - 1)
                }
                env.putIfAbsent(key, value)
            }
        }

        private fun isQuoted(value: String): Boolean {
            val doubleQuoted = value.startsWith('"') && value.endsWith('"')
            val singleQuoted = value.startsWith('\'') && value.endsWith('\'')
            // A lone quote character is not a quoted value; stripping it would throw.
            return value.length > 1 && (doubleQuoted || singleQuoted)
        }
    }
}

private fun exitedEarly(
    exit: Int,
    output: String,
): Nothing = error("$SERVER_EXITED (exit=$exit)" + if (output.isEmpty()) "" else "\n$output")

private const val SERVER_EXITED = "Server process exited before becoming ready"
private const val CANCELLED = "Server start was cancelled."
private const val READY_TIMEOUT_MINUTES = 3L
private const val HEALTH_POLL_MS = 400L
private const val OUTPUT_DRAIN_MS = 2_000L
private const val STOP_TIMEOUT_SECONDS = 5L
private const val HTTP_SUCCESS_MIN = 200
private const val HTTP_SUCCESS_MAX = 299
