package org.gsio.kinfer.devtools

import org.gsio.kinfer.nativetools.digest
import java.net.URI
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

internal data class PinnedTool(
    val artifact: String,
    val sha256: String,
)

internal val KOVER_TOOLS =
    mapOf(
        "kover-cli" to
            PinnedTool(
                "org/jetbrains/kotlinx/kover-cli/0.9.11/kover-cli-0.9.11.jar",
                "6889035c98fd91484f0d37e799d73a58322a64bdcba446a2cc3a6cdaf7ff6d56",
            ),
        "kover-agent" to
            PinnedTool(
                "org/jetbrains/kotlinx/kover-jvm-agent/0.9.11/kover-jvm-agent-0.9.11.jar",
                "f1f861d50ccffd207ad6b4472da038d27961a396c5674ba7f850c01a15287bc0",
            ),
    )
private const val DOWNLOAD_TIMEOUT = 120_000

internal fun ensureTool(
    tool: PinnedTool,
    cache: Path,
    baseUrl: String = "https://repo.maven.apache.org/maven2",
): Path {
    // The original agent filename is required by its manifest Boot-Class-Path.
    val target = cache.resolve(tool.artifact.substringAfterLast('/'))
    if (Files.isRegularFile(target) && digest(target) == tool.sha256) return target
    Files.createDirectories(cache)
    val temporary = Files.createTempFile(cache, ".quality-", ".part")
    try {
        val connection = URI("$baseUrl/${tool.artifact}").toURL().openConnection()
        connection.connectTimeout = DOWNLOAD_TIMEOUT
        connection.readTimeout = DOWNLOAD_TIMEOUT
        connection.getInputStream().use { Files.copy(it, temporary, StandardCopyOption.REPLACE_EXISTING) }
        check(digest(temporary) == tool.sha256) { "Checksum mismatch for ${target.fileName}" }
        Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    } finally {
        Files.deleteIfExists(temporary)
    }
    return target
}

internal fun runCommand(
    args: List<String>,
    root: Path,
): Int {
    println("+ ${args.joinToString(" ")}")
    return ProcessBuilder(args)
        .directory(root.toFile())
        .inheritIO()
        .start()
        .waitFor()
}
