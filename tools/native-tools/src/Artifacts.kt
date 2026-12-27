package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import org.apache.commons.compress.archivers.zip.ZipFile
import java.io.InputStream
import java.io.OutputStream
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.time.Duration

private const val DOWNLOAD_TIMEOUT_SECONDS = 60L
private const val HTTP_OK = 200

internal fun openZip(path: Path): ZipFile = ZipFile.builder().setPath(path).get()

fun verifyPinned(
    path: Path,
    spec: JsonObject,
) {
    val expected = spec["sha256"].stringOrNull() ?: ""
    if (!SHA256.matches(expected) || digest(path) != expected) fail("Unpinned or corrupt input: $path")
    if (Files.size(path) > LIMIT) fail("Oversized input: $path")
}

/**
 * Copies an input, or a jar entry, to [destination].
 * When [verify] is true (default), the source must match the lock SHA-256. Volatile system license
 * notices set [verify] to false so apt-updated `/usr/share/doc/...` files can still be packaged.
 */
fun copyArtifact(
    spec: JsonObject,
    inputs: Path,
    destination: Path,
    verify: Boolean = true,
) {
    val source = inputPath(inputs, spec["path"].stringOrNull())
    if (verify) verifyPinned(source, spec)
    if (Files.size(source) > LIMIT) fail("Oversized input: $source")
    Files.createDirectories(destination.parent)
    val entryName = spec["entry"]
    if (entryName != null) {
        val name = entryName.stringOrNull()
        safePath(name)
        openZip(source).use { archive ->
            val entry = archive.getEntry(name) ?: fail("Missing jar entry: $name")
            if (entry.isUnixSymlink || entry.size > LIMIT) fail("Native jar entry is a symlink or oversized")
            archive.getInputStream(entry).use { Files.copy(it, destination) }
        }
    } else {
        if (!Files.isRegularFile(source)) fail("Not a regular artifact: $source")
        Files.copy(source, destination, StandardCopyOption.REPLACE_EXISTING)
    }
}

/** Downloads a declared HTTPS input, refusing redirects away from HTTPS and anything over [LIMIT]. */
fun downloadHttps(
    url: String,
    destination: Path,
) {
    val client =
        HttpClient
            .newBuilder()
            .followRedirects(HttpClient.Redirect.NORMAL)
            .connectTimeout(Duration.ofSeconds(DOWNLOAD_TIMEOUT_SECONDS))
            .build()
    val request =
        HttpRequest
            .newBuilder(URI(url))
            .timeout(Duration.ofSeconds(DOWNLOAD_TIMEOUT_SECONDS))
            .GET()
            .build()
    val response = client.send(request, HttpResponse.BodyHandlers.ofInputStream())
    response.body().use { body ->
        if (response.uri().scheme != "https") fail("Acquisition redirected away from HTTPS")
        if (response.statusCode() != HTTP_OK) fail("Download failed with HTTP ${response.statusCode()}: $url")
        Files.newOutputStream(destination).use { copyBounded(body, it) }
    }
}

private fun copyBounded(
    input: InputStream,
    output: OutputStream,
) {
    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
    var total = 0L
    var size = input.read(buffer)
    while (size >= 0) {
        total += size
        if (total > LIMIT) fail("Download exceeds size bound")
        output.write(buffer, 0, size)
        size = input.read(buffer)
    }
}

/** Verifies locally present inputs. Only [allowDownload] permits fetching missing HTTPS inputs with SHA-256 pins. */
fun acquire(
    lockPath: Path,
    inputs: Path,
    target: String,
    allowDownload: Boolean = false,
    download: (String, Path) -> Unit = ::downloadHttps,
) {
    checkTarget(target)
    val config = readLock(lockPath).obj("platforms").obj(target)
    val specs =
        config
            .arr("artifacts")
            .map { it.asObject("artifact") }
            .filterNot { hostProvidedArtifact(it, target) }
            .flatMap { spec ->
                val licenses =
                    (spec["licenses"] as? JsonArray)
                        .orEmpty()
                        .map { it.asObject("license") }
                        .filterNot { volatileSystemLicense(it, target) }
                listOf(spec) + licenses
            }
    for (spec in specs) {
        val path = inputPath(inputs, spec["path"].stringOrNull())
        if (Files.exists(path)) {
            verifyPinned(path, spec)
        } else {
            fetch(spec, path, allowDownload, download)
        }
    }
}

private fun fetch(
    spec: JsonObject,
    path: Path,
    allowDownload: Boolean,
    download: (String, Path) -> Unit,
) {
    val url = spec["url"].stringOrNull() ?: ""
    if (!allowDownload || !url.startsWith("https://") || !SHA256.matches(spec["sha256"].stringOrNull() ?: "")) {
        fail("Missing pinned input ${spec["path"].stringOrNull()}; acquisition requires HTTPS URL, SHA-256, and --allow-download")
    }
    Files.createDirectories(path.parent)
    val temporary = Files.createTempFile(path.parent, ".acquire-", ".part")
    try {
        download(url, temporary)
        verifyPinned(temporary, spec)
        Files.move(temporary, path, StandardCopyOption.REPLACE_EXISTING)
    } finally {
        Files.deleteIfExists(temporary)
    }
}
