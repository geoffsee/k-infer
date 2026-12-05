package org.gsio.kinfer.devtools

import com.sun.net.httpserver.HttpServer
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.gsio.kinfer.nativetools.digest
import java.net.InetSocketAddress
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicInteger
import kotlin.io.path.writeText

private const val HTTP_OK = 200
private const val HTTP_NOT_FOUND = 404
internal const val MODEL = "tiny"
internal const val VERSION = "1.0.0"
internal const val MODEL_CONFIG = "name: \"tiny\"\nbackend: \"metal\"\nmax_batch_size: 0\n"
internal val MODEL_FILES =
    linkedMapOf(
        "config.pbtxt" to MODEL_CONFIG.toByteArray(),
        "1/model.safetensors" to "fake-safetensors-payload".toByteArray(),
        "1/tokenizer.json" to "{}".toByteArray(),
    )

internal fun seedModelStore(store: Path) {
    val artifactRoot = store.resolve("models/models/$MODEL/$VERSION")
    val entries =
        buildJsonArray {
            MODEL_FILES.forEach { (name, body) ->
                val file = artifactRoot.resolve("files/$name")
                Files.createDirectories(file.parent)
                Files.write(file, body)
                add(
                    buildJsonObject {
                        put("path", name)
                        put("size", body.size)
                        put("sha256", digest(file))
                    },
                )
            }
        }
    artifactRoot.resolve("artifact.json").writeText(
        buildJsonObject {
            put("modelId", MODEL)
            put("version", VERSION)
            put("createdAt", "2026-01-01T00:00:00Z")
            put("files", entries)
        }.toString(),
    )
}

internal class StoreServer(
    store: Path,
) : AutoCloseable {
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    val requests = AtomicInteger()
    val endpoint: String get() = "http://127.0.0.1:${server.address.port}"

    init {
        server.createContext("/") { exchange ->
            exchange.use {
                requests.incrementAndGet()
                val path = store.resolve(exchange.requestURI.path.removePrefix("/")).normalize()
                val found = path.startsWith(store) && Files.isRegularFile(path)
                val uri = exchange.requestURI
                if (path == store.resolve("models") && "list-type=2" in uri.query.orEmpty().split('&')) {
                    val prefix =
                        uri.query
                            .split('&')
                            .firstOrNull { it.startsWith("prefix=") }
                            ?.removePrefix("prefix=")
                            .orEmpty()
                    val body = listObjects(path, prefix).toByteArray()
                    exchange.sendResponseHeaders(HTTP_OK, body.size.toLong())
                    exchange.responseBody.write(body)
                } else if (found) {
                    exchange.sendResponseHeaders(HTTP_OK, Files.size(path))
                    Files.newInputStream(path).use { it.copyTo(exchange.responseBody) }
                } else {
                    exchange.sendResponseHeaders(HTTP_NOT_FOUND, -1)
                }
            }
        }
        server.start()
    }

    override fun close() {
        server.stop(0)
    }
}

private fun listObjects(
    bucket: Path,
    prefix: String,
): String =
    Files.walk(bucket).use { paths ->
        val entries =
            paths
                .filter(Files::isRegularFile)
                .map { bucket.relativize(it).joinToString("/") }
                .filter { it.startsWith(prefix) }
                .sorted()
                .toList()
                .joinToString("") { "<Contents><Key>$it</Key></Contents>" }
        "<ListBucketResult><IsTruncated>false</IsTruncated>$entries</ListBucketResult>"
    }
