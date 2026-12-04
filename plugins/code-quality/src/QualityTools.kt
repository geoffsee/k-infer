package org.gsio.kinfer.quality

import org.jetbrains.amper.plugins.ExecutionAvoidance
import org.jetbrains.amper.plugins.Output
import org.jetbrains.amper.plugins.TaskAction
import java.net.URI
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

internal const val KTLINT_ARTIFACT = "com/pinterest/ktlint/ktlint-cli/1.8.0/ktlint-cli-1.8.0-all.jar"
internal const val KTLINT_SHA = "369ad2b789f95a011f807e1fcb690ccef80bd7cd014fd139e73ae82dcc0baeab"
internal const val DETEKT_ARTIFACT = "io/gitlab/arturbosch/detekt/detekt-cli/1.23.8/detekt-cli-1.23.8-all.jar"
internal const val DETEKT_SHA = "3afe89a11120303c73c9bdda3d8fe558dd9070a6937d27819ddc04b275381245"
private const val DOWNLOAD_TIMEOUT_MILLIS = 120_000

internal fun digest(path: Path): String {
    val hash = MessageDigest.getInstance("SHA-256")
    Files.newInputStream(path).use { input ->
        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
        var size = input.read(buffer)
        while (size >= 0) {
            hash.update(buffer, 0, size)
            size = input.read(buffer)
        }
    }
    return hash.digest().joinToString("") { "%02x".format(it) }
}

internal fun provision(
    target: Path,
    expected: String,
    download: (Path) -> Unit,
) {
    if (Files.isRegularFile(target) && digest(target) == expected) return
    Files.createDirectories(target.parent)
    val temporary = Files.createTempFile(target.parent, ".quality-", ".part")
    try {
        download(temporary)
        check(digest(temporary) == expected) { "Checksum mismatch for ${target.fileName}" }
        Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    } finally {
        Files.deleteIfExists(temporary)
    }
}

private fun downloadTool(
    artifact: String,
    expected: String,
    outputDir: Path,
) {
    provision(outputDir.resolve("tool.jar"), expected) { temporary ->
        val connection = URI("https://repo.maven.apache.org/maven2/$artifact").toURL().openConnection()
        connection.connectTimeout = DOWNLOAD_TIMEOUT_MILLIS
        connection.readTimeout = DOWNLOAD_TIMEOUT_MILLIS
        connection.getInputStream().use { input ->
            Files.copy(input, temporary, StandardCopyOption.REPLACE_EXISTING)
        }
    }
}

// Verify cached bytes on every invocation, not just their timestamps.
@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun ktlintTool(
    @Output outputDir: Path,
) {
    downloadTool(KTLINT_ARTIFACT, KTLINT_SHA, outputDir)
}

@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun detektTool(
    @Output outputDir: Path,
) {
    downloadTool(DETEKT_ARTIFACT, DETEKT_SHA, outputDir)
}
