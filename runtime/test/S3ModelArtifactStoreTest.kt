package org.gsio.kkt.runtime

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.io.ByteArrayOutputStream
import java.net.InetSocketAddress
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.writeBytes
import kotlin.io.path.writeText
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Exercises the S3 store against a minimal path-style HTTP server, including anonymous access
 * (unsigned requests must succeed; a signed request would fail against this server).
 */
class S3ModelArtifactStoreTest {
    private val objects = mutableMapOf<String, ByteArray>()
    private var rejectSigned = true
    private val server =
        HttpServer.create(InetSocketAddress(java.net.InetAddress.getLoopbackAddress(), 0), 0).also {
            it.createContext("/") { exchange -> handle(exchange) }
            it.start()
        }

    private fun handle(exchange: HttpExchange) {
        exchange.use { call ->
            if (rejectSigned && call.requestHeaders.getFirst("Authorization") != null) {
                call.sendResponseHeaders(403, -1)
                return
            }
            // Path-style URL: /<bucket>/<key>. Store objects by key.
            val key =
                call.requestURI.path
                    .removePrefix("/")
                    .substringAfter('/')
            val body = objects[key]
            if (body == null) {
                call.sendResponseHeaders(404, -1)
            } else {
                call.sendResponseHeaders(200, body.size.toLong())
                call.responseBody.use { it.write(body) }
            }
        }
    }

    @AfterTest
    fun stop() = server.stop(0)

    private fun config(): ModelStoreConfig =
        ModelStoreConfig(
            endpointUrl = "http://127.0.0.1:${server.address.port}",
            region = "us-east-1",
            bucket = "models",
            credentialMode = CredentialMode.Anonymous,
        )

    @Test
    fun readsIndexManifestAndStreamsWithoutSigning() {
        val fixture = ArtifactFixture(Files.createTempDirectory("s3store"))
        val manifestBytes = fixture.manifestBytes()
        val manifest = ModelArtifacts.parseManifest(manifestBytes)
        objects["models/model-store.json"] = fixture.index("1.0.0" to true)
        objects["models/tiny/1.0.0/artifact.json"] = manifestBytes
        manifest.files.forEach { file ->
            objects["models/tiny/1.0.0/files/${file.path}"] = fixture.files.getValue(file.path).encodeToByteArray()
        }

        ModelStoreConfig.run {
            S3ModelArtifactStore(config()).use { store ->
                val index =
                    kotlinx.coroutines.runBlocking {
                        ModelArtifacts.parseIndex(store.index())
                    }
                assertEquals(listOf("tiny"), index.models.map { it.id })
                val parsed =
                    kotlinx.coroutines.runBlocking {
                        ModelArtifacts.parseManifest(store.manifest("tiny", "1.0.0"))
                    }
                assertEquals(manifest, parsed)

                val destination = Files.createTempFile("download", "bin").also(Files::delete)
                var bytes = 0L
                kotlinx.coroutines.runBlocking {
                    store.download("tiny", "1.0.0", manifest.files.first(), destination) { n -> bytes += n }
                }
                assertEquals(manifest.files.first().size, bytes)
                assertEquals(fixture.files.getValue(manifest.files.first().path), Files.readString(destination))
            }
        }
    }

    @Test
    fun rejectsSizeMismatchAndTruncation() {
        val fixture = ArtifactFixture(Files.createTempDirectory("s3store"))
        val manifest = ModelArtifacts.parseManifest(fixture.manifestBytes())
        objects["models/tiny/1.0.0/artifact.json"] = fixture.manifestBytes()
        val file = manifest.files.first()
        objects["models/tiny/1.0.0/files/${file.path}"] = "short".encodeToByteArray()

        S3ModelArtifactStore(config()).use { store ->
            val destination = Files.createTempFile("download", "bin").also(Files::delete)
            val error =
                assertFailsWith<IllegalArgumentException> {
                    kotlinx.coroutines.runBlocking {
                        store.download("tiny", "1.0.0", file, destination) {}
                    }
                }
            assertTrue(error.message!!.contains("Truncated") || error.message!!.contains("size"), error.message)
        }
    }

    @Test
    fun rejectsOversizedIndexObjects() {
        objects["models/model-store.json"] = ByteArray(MAX_MODEL_MANIFEST_BYTES + 1)
        S3ModelArtifactStore(config()).use { store ->
            assertFailsWith<IllegalArgumentException> {
                kotlinx.coroutines.runBlocking { store.index() }
            }
        }
    }
}
