package org.gsio.kkt.runtime

import kotlinx.coroutines.runBlocking
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit

private const val READY_PROBE_MAX_TOKENS = 8

private const val REPLY_PREVIEW_CHARS = 40

private const val SNAPSHOT_ERROR_PREVIEW_CHARS = 200

private const val MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024

private const val VMMAP_TIMEOUT_SECONDS = 15L

/** Library paths that must be mapped into the process: the loaded JNI/Triton stack plus the backend. */
internal fun expectedMappedLibraries(
    loaded: List<Path>,
    backends: Path,
    platform: NativePlatform,
): List<Path> = loaded + listOf(backends.resolve("${platform.backend}/libtriton_${platform.backend}.so"))

/**
 * Library paths named by a `vmmap` or `/proc/self/maps` [snapshot], restricted to [names].
 * [exists] resolves macOS firmlinks and is injectable so the parsing can be tested without vmmap.
 */
internal fun mappedLibraryPaths(
    snapshot: String,
    names: Set<String>,
    platform: NativePlatform,
    exists: (Path) -> Boolean = { Files.exists(it) },
): Set<Path> =
    snapshot
        .lines()
        .mapNotNull { line ->
            Regex("\\s(/[^\\n]+)$")
                .find(line)
                ?.groupValues
                ?.get(1)
                ?.trim()
        }.map { Path.of(it).normalize() }
        .filter { it.fileName?.toString() in names }
        .map { mapped ->
            // vmmap reports macOS firmlinked paths without their /private prefix.
            val privatePath = Path.of("/private").resolve(mapped.root.relativize(mapped))
            if (platform == NativePlatform.Metal && !mapped.startsWith("/private") && exists(privatePath)) {
                privatePath
            } else {
                mapped
            }
        }.toSet()

/** The OS view of this process: the kernel map on Linux, `vmmap` of our own pid on macOS. */
internal fun nativeProcessMapsSnapshot(platform: NativePlatform): String {
    if (platform == NativePlatform.Cuda) return Files.readString(Path.of("/proc/self/maps"))
    val process =
        ProcessBuilder("/usr/bin/vmmap", "-w", ProcessHandle.current().pid().toString())
            .redirectErrorStream(true)
            .start()
    val bytes = process.inputStream.readNBytes(MAX_SNAPSHOT_BYTES + 1)
    check(
        process.waitFor(VMMAP_TIMEOUT_SECONDS, TimeUnit.SECONDS) &&
            process.exitValue() == 0 &&
            bytes.size <= MAX_SNAPSHOT_BYTES,
    ) {
        "Cannot verify actual mapped libraries: ${bytes.decodeToString().take(SNAPSHOT_ERROR_PREVIEW_CHARS)}"
    }
    return bytes.decodeToString()
}

internal fun verifyMappedLibraries(
    root: Path,
    expected: List<Path>,
    mapped: Set<Path>,
) {
    check(expected.all { it.toAbsolutePath().normalize() in mapped } && mapped.all { it.startsWith(root) }) {
        "Mapped native libraries differ from selected bundle: expected=$expected actual=$mapped"
    }
}

/**
 * Fresh-process check used by `scripts/native-integration-test.sh`: provisions the embedded or
 * explicitly selected bundle, loads JNI/Triton from it, serves a real request, and prints the
 * library paths actually loaded.
 */
object NativeIntegrationCheck {
    @JvmStatic
    fun main(args: Array<String>) {
        val repository = Path.of(args[0]).toAbsolutePath().normalize()
        require(Files.isDirectory(repository)) { "Model repository not found: $repository" }
        val service =
            TritonMetalService.tryCreateFromEnvironment(explicitModelRepo = repository.toString())
                ?: error("Local Triton service was not created; see the reported provisioning failure above.")
        service.use {
            val status = it.status()
            check(status.serverReady && status.modelReady) { "Server/model not ready: $status" }
            val reply =
                runBlocking {
                    it
                        .generateWithMetrics(
                            promptOrChatMl = "<|im_start|>user\nReply with the word ready.<|im_end|>\n<|im_start|>assistant\n",
                            maxTokens = READY_PROBE_MAX_TOKENS,
                            temperature = 0.0f,
                            includeMetrics = false,
                        ).reply
                }
            check(reply.isNotBlank()) { "Empty inference reply" }
            val loaded = NativeRuntime.loadedPaths()
            val root = NativeRuntime.selectedRoot() ?: error("No native bundle selected")
            check(loaded.isNotEmpty() && loaded.all { path -> path.startsWith(root) }) {
                "Loaded libraries outside the selected bundle: $loaded"
            }
            reportMappedLibraries(root, loaded, Path.of(status.backendDirectoryPath))
            println("backendDir=${status.backendDirectoryPath}")
            println("bundleRoot=$root")
            println("loaded=${loaded.size} libraries, first=${loaded.first()}, last=${loaded.last()}")
            println("apiVersion=${status.apiVersion} model=${status.modelName} reply=${reply.trim().take(REPLY_PREVIEW_CHARS)}")
            println("NATIVE_INTEGRATION_OK")
        }
    }

    private fun reportMappedLibraries(
        root: Path,
        loaded: List<Path>,
        backends: Path,
    ) {
        val platform = NativePlatform.detect()
        val expected = expectedMappedLibraries(loaded, backends, platform)
        val names = expected.map { it.fileName.toString() }.toSet()
        val mapped = mappedLibraryPaths(nativeProcessMapsSnapshot(platform), names, platform)
        verifyMappedLibraries(root, expected, mapped)
        println("mapped=${mapped.size} verified library paths")
    }
}
