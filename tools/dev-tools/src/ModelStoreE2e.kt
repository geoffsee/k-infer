package org.gsio.kinfer.devtools

import kotlinx.serialization.json.jsonObject
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit
import kotlin.io.path.writeText

private const val SERVER_PORT = 8080
private const val START_SECONDS = 120L
private const val LOAD_SECONDS = 180L
private const val STOP_SECONDS = 10L
private val TERMINAL_STATES = setOf("ready", "failed", "cancelled")

internal fun modelStoreE2e(
    root: Path,
    run: (List<String>, Path) -> Int = ::runCommand,
) {
    ServerSocket().use { it.bind(InetSocketAddress("127.0.0.1", SERVER_PORT)) }
    check(run(listOf(root.resolve("kotlin").toString(), "package", "-m", "server", "-f", "executable-jar"), root) == 0) {
        "Could not package server"
    }
    val work = Files.createTempDirectory("k-infer-model-e2e-")
    println("Model-store e2e workspace: $work")
    try {
        seedModelStore(work.resolve("store"))
        StoreServer(work.resolve("store")).use { store ->
            val server = startServer(root, work, store.endpoint)
            try {
                exerciseModelStore(E2eHttp("http://127.0.0.1:$SERVER_PORT"), work, store, server)
            } finally {
                stop(server)
            }
        }
    } catch (error: IllegalStateException) {
        System.err.println("Server diagnostics: ${work.resolve("server.log")}")
        throw error
    }
    check(work.toFile().deleteRecursively()) { "Cannot remove e2e workspace: $work" }
}

private fun stop(server: Process) {
    server.destroy()
    if (server.waitFor(STOP_SECONDS, TimeUnit.SECONDS)) return
    server.destroyForcibly()
    check(server.waitFor(STOP_SECONDS, TimeUnit.SECONDS)) { "Server did not stop" }
}

private fun startServer(
    root: Path,
    work: Path,
    endpoint: String,
): Process {
    val props = work.resolve("model-store.properties")
    props.writeText(
        "endpoint = $endpoint\nregion = us-east-1\nbucket = models\nprefix = models\ncredential-mode = anonymous\n",
    )
    val repo = Files.createDirectories(work.resolve("local-repo"))
    val jar = root.resolve("build/tasks/_server_executableJarJvm/server-jvm-executable.jar")
    return ProcessBuilder("java", "-jar", jar.toString())
        .directory(root.toFile())
        .redirectErrorStream(true)
        .redirectOutput(work.resolve("server.log").toFile())
        .apply {
            // Keep credentials and unrelated model/runtime overrides out of this isolated check.
            environment().keys.removeIf { it.startsWith("TRITON_") || it.startsWith("K_INFER_") || it.startsWith("AWS_") }
            environment().putAll(
                mapOf(
                    "GATEWAY_JOIN" to "off",
                    "K_INFER_MODEL_STORE_CONFIG" to props.toString(),
                    "K_INFER_MODEL_CACHE" to work.resolve("cache").toString(),
                    "TRITON_MODEL_REPOSITORY" to repo.toString(),
                    "K_INFER_BACKEND" to "local",
                ),
            )
        }.start()
}

private fun cacheEntry(work: Path): Path? {
    val cache = work.resolve("cache/$MODEL")
    if (!Files.isDirectory(cache)) return null
    return Files.list(cache).use { paths ->
        paths.filter { Files.isDirectory(it) && it.fileName.toString().startsWith("$VERSION-") }.findFirst().orElse(null)
    }
}

private fun terminal(http: E2eHttp): String {
    var state = ""
    awaitCondition(LOAD_SECONDS, "terminal model load") {
        state =
            http
                .get("/health")
                .getValue("modelLoad")
                .jsonObject
                .text("state")
        state in TERMINAL_STATES
    }
    println("terminal load state: $state")
    return state
}

private fun exerciseModelStore(
    http: E2eHttp,
    work: Path,
    store: StoreServer,
    server: Process,
) {
    awaitCondition(START_SECONDS, "server startup") {
        check(server.isAlive) { "Server exited: ${server.exitValue()}" }
        http.available()
    }
    check("$MODEL@$VERSION" in modelIds(http.get("/v1/models"))) { "Uncached remote model was not discovered" }
    println("settings: ${http.post("/settings", """{"modelName":"$MODEL"}""").text("message")}")
    awaitCondition(LOAD_SECONDS, "verified cache promotion") { cacheEntry(work) != null }
    val entry = checkNotNull(cacheEntry(work))
    MODEL_FILES.forEach { (name, expected) ->
        check(Files.readAllBytes(entry.resolve("repo/$MODEL/$name")).contentEquals(expected)) { "Materialized file differs: $name" }
    }
    check(store.requests.get() > 0) { "Store was not contacted" }
    println("materialized repo verified: ${entry.fileName}")
    terminal(http)
    val ids = modelIds(http.get("/v1/models"))
    check("$MODEL@$VERSION" in ids) { "Remote version missing from /v1/models: $ids" }
    println("v1 models: $ids")
    store.close()
    println("offline settings: ${http.post("/settings", """{"modelName":"$MODEL","modelVersion":"$VERSION"}""").text("message")}")
    terminal(http)
    val progress = http.get("/health").getValue("modelLoad").jsonObject
    check("Downloading" !in progress.text("message")) { "Offline load re-downloaded" }
    check(cacheEntry(work) == entry) { "Offline cache entry changed" }
    println("E2E OK (materialization, remote versions, offline cache reuse)")
}
