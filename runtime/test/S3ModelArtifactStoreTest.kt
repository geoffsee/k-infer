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
            val body =
                if (call.requestURI.rawQuery
                        .orEmpty()
                        .contains("list-type=2")
                ) {
                    val second = call.requestURI.rawQuery.contains("continuation-token=next")
                    val keys = if (second) objects.keys else listOf("models/org/repo/revision/config.json", "models/invalid/")
                    val continuation = if (second) "" else "<NextContinuationToken>next</NextContinuationToken>"
                    (
                        "<ListBucketResult><IsTruncated>${!second}</IsTruncated>$continuation" +
                            keys.joinToString("") { "<Contents><Key>$it</Key><Size>${objects[it]?.size ?: 0}</Size></Contents>" } +
                            "</ListBucketResult>"
                    ).encodeToByteArray()
                } else {
                    objects[key]
                }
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
    fun listsModelsAndReadsManifestAndStreamsWithoutSigning() {
        val fixture = ArtifactFixture(Files.createTempDirectory("s3store"))
        val manifestBytes = fixture.manifestBytes()
        val manifest = ModelArtifacts.parseManifest(manifestBytes)
        objects["models/tiny/1.0.0/artifact.json"] = manifestBytes
        manifest.files.forEach { file ->
            objects["models/tiny/1.0.0/files/${file.path}"] = fixture.files.getValue(file.path).encodeToByteArray()
        }

        ModelStoreConfig.run {
            S3ModelArtifactStore(config()).use { store ->
                val listed = kotlinx.coroutines.runBlocking { store.listModels() }
                // The namespaced key stays unlisted because loading refuses ids containing '/'.
                assertEquals(listOf(StoredModel("tiny", "1.0.0")), listed)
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
    fun originalShardedSnapshotDownloadsOnlyReferencedWeightsAndReusesCacheOffline() {
        val prefix = "models/merged/revision/"
        objects[prefix + "config.json"] = """{"model_type":"lfm2_moe","dtype":"bfloat16"}""".encodeToByteArray()
        objects[prefix + "tokenizer.json"] = "{}".encodeToByteArray()
        objects[prefix + "model.safetensors.index.json"] =
            """{"weight_map":{"w1":"first.safetensors","w2":"last.safetensors"}}""".encodeToByteArray()
        listOf("first.safetensors", "last.safetensors", "adapter/adapter_model.safetensors").forEach {
            objects[prefix + it] = it.encodeToByteArray()
        }
        val cache = ModelCache(Files.createTempDirectory("raw-cache"))
        val repo = Files.createTempDirectory("raw-repo")
        val provisioner = ModelProvisioner(config(), cache)
        S3ModelArtifactStore(config()).use { store ->
            val models = kotlinx.coroutines.runBlocking { store.listModels() }
            assertTrue(models.single { it.id == "merged" }.loadable)
        }
        val loaded = requireNotNull(provisioner.provision(repo, "merged", "revision", true))
        val files = loaded.repository.resolve("merged")
        assertTrue("cuda" in Files.readString(files.resolve("config.pbtxt")))
        assertEquals("last.safetensors", Files.readString(files.resolve("1/last.safetensors")))
        assertTrue(Files.notExists(files.resolve("1/adapter")))
        objects.clear()
        assertEquals(loaded, provisioner.provision(repo, "merged", "revision", false))
    }

    @Test
    fun flatModelOptSnapshotKeepsTheBucketIdInTheCache() {
        val prefix = "models/flat/"
        objects[prefix + "config.json"] =
            """{"model_type":"lfm2_moe","quantization_config":{"quant_algo":"NVFP4"}}""".encodeToByteArray()
        objects[prefix + "tokenizer.json"] = "{}".encodeToByteArray()
        objects[prefix + "model.safetensors"] = byteArrayOf(1, 2, 3)
        val repo = Files.createTempDirectory("repo")
        val cache = ModelCache(Files.createTempDirectory("raw-cache"))
        val provisioner = ModelProvisioner(config(), cache)
        val loaded = provisioner.provision(repo, "flat", null, true)
        assertEquals("flat", cache.list().single().ref)
        objects.clear()
        assertEquals(loaded, provisioner.provision(repo, "flat", null, false))
    }

    @Test
    fun rawSnapshotRejectsTraversalInShardIndexBeforeFetchingWeights() {
        val prefix = "models/raw/"
        objects[prefix + "config.json"] = """{"model_type":"lfm2_moe","dtype":"bfloat16"}""".encodeToByteArray()
        objects[prefix + "model.safetensors.index.json"] = """{"weight_map":{"w":"../bad.safetensors"}}""".encodeToByteArray()
        val cache = ModelCache(Files.createTempDirectory("raw-cache"))
        val error =
            assertFailsWith<IllegalArgumentException> {
                ModelProvisioner(config(), cache).provision(Files.createTempDirectory("repo"), "raw", null, true)
            }
        assertTrue("shard list" in error.message.orEmpty())
        assertTrue(cache.list().isEmpty())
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
    fun rejectsOversizedManifestObjects() {
        objects["models/tiny/v1/artifact.json"] = ByteArray(MAX_MODEL_MANIFEST_BYTES + 1)
        S3ModelArtifactStore(config()).use { store ->
            assertFailsWith<IllegalArgumentException> {
                kotlinx.coroutines.runBlocking { store.manifest("tiny", "v1") }
            }
        }
    }
}
