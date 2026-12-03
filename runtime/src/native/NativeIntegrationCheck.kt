package org.gsio.kkt.runtime

import kotlinx.coroutines.runBlocking
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit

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
                            maxTokens = 8,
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
            verifyMappedLibraries(root, loaded, Path.of(status.backendDirectoryPath))
            println("backendDir=${status.backendDirectoryPath}")
            println("bundleRoot=$root")
            println("loaded=${loaded.size} libraries, first=${loaded.first()}, last=${loaded.last()}")
            println("apiVersion=${status.apiVersion} model=${status.modelName} reply=${reply.trim().take(40)}")
            println("NATIVE_INTEGRATION_OK")
        }
    }

    private fun verifyMappedLibraries(
        root: Path,
        loaded: List<Path>,
        backends: Path,
    ) {
        val platform = NativePlatform.detect()
        val expected = loaded + listOf(backends.resolve("${platform.backend}/libtriton_${platform.backend}.so"))
        val names = expected.map { it.fileName.toString() }.toSet()
        val snapshot =
            if (platform == NativePlatform.Cuda) {
                Files.readString(Path.of("/proc/self/maps"))
            } else {
                val process =
                    ProcessBuilder("/usr/bin/vmmap", "-w", ProcessHandle.current().pid().toString())
                        .redirectErrorStream(true)
                        .start()
                val bytes = process.inputStream.readNBytes(4 * 1024 * 1024 + 1)
                check(process.waitFor(15, TimeUnit.SECONDS) && process.exitValue() == 0 && bytes.size <= 4 * 1024 * 1024) {
                    "Cannot verify actual mapped libraries: ${bytes.decodeToString().take(200)}"
                }
                bytes.decodeToString()
            }
        val paths =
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
                    if (platform == NativePlatform.Metal && !mapped.startsWith("/private") &&
                        Files.exists(privatePath)
                    ) {
                        privatePath
                    } else {
                        mapped
                    }
                }.toSet()
        check(expected.all { it.toAbsolutePath().normalize() in paths } && paths.all { it.startsWith(root) }) {
            "Mapped native libraries differ from selected bundle: expected=$expected actual=$paths"
        }
        println("mapped=${paths.size} verified library paths")
    }
}
