package org.gsio.kkt.runtime

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import java.net.InetSocketAddress
import java.net.URLDecoder
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class SnapshotSafetyRegressionTest {
    @Test
    fun listingOmitsIdsRejectedByLoading() =
        withStore(adapter = false) { config ->
            S3ModelArtifactStore(config).use { store ->
                val models = runBlocking { store.listModels() }
                assertEquals(listOf("tiny"), models.map { it.id })
                models.forEach { model ->
                    requireSafeModelSegment("id", model.id)
                    model.version?.let { requireSafeModelSegment("version", it) }
                }
                assertFailsWith<IllegalArgumentException> { runBlocking { store.versions("org/model") } }
            }
        }

    @Test
    fun unappliedAdapterIsRejectedBeforeWeightsAreDownloaded() =
        withStore(adapter = true) { config ->
            val cache = ModelCache(Files.createTempDirectory("adapter-cache"))
            val error =
                assertFailsWith<IllegalArgumentException> {
                    ModelProvisioner(config, cache).provision(Files.createTempDirectory("adapter-repo"), "tiny", null, true)
                }
            assertTrue("unapplied adapter" in error.message.orEmpty().lowercase(), error.message)
            assertTrue(cache.list().isEmpty())
        }

    private fun withStore(
        adapter: Boolean,
        block: (ModelStoreConfig) -> Unit,
    ) {
        val objects =
            mutableMapOf(
                "tiny/config.json" to """{"model_type":"lfm2_moe","dtype":"bfloat16"}""",
                "tiny/tokenizer.json" to "{}",
                "tiny/model.safetensors" to "weights must not be fetched when an adapter exists",
                "org/model/revision/config.json" to "{}",
            )
        if (adapter) objects["tiny/adapter/adapter_model.safetensors"] = "adapter"
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { call ->
            call.use {
                val query =
                    call.requestURI.rawQuery.orEmpty().split('&').associate {
                        URLDecoder.decode(it.substringBefore('='), "UTF-8") to URLDecoder.decode(it.substringAfter('=', ""), "UTF-8")
                    }
                val body =
                    if (query["list-type"] == "2") {
                        val prefix = query["prefix"].orEmpty()
                        val keys = objects.keys.filter { it.startsWith(prefix) }
                        val delimiter = query["delimiter"]
                        val direct = keys.filter { delimiter == null || !it.removePrefix(prefix).contains(delimiter) }
                        val dirs =
                            if (delimiter == null) {
                                emptySet()
                            } else {
                                keys
                                    .filter { it !in direct }
                                    .map { prefix + it.removePrefix(prefix).substringBefore(delimiter) + delimiter }
                                    .toSet()
                            }
                        "<ListBucketResult><IsTruncated>false</IsTruncated>" +
                            direct.joinToString("") { "<Contents><Key>$it</Key><Size>${objects.getValue(it).length}</Size></Contents>" } +
                            dirs.joinToString("") { "<CommonPrefixes><Prefix>$it</Prefix></CommonPrefixes>" } + "</ListBucketResult>"
                    } else {
                        objects[call.requestURI.path.removePrefix("/models/")]
                    }
                if (body == null) {
                    call.sendResponseHeaders(404, -1)
                } else {
                    val bytes = body.encodeToByteArray()
                    call.sendResponseHeaders(200, bytes.size.toLong())
                    call.responseBody.use { it.write(bytes) }
                }
            }
        }
        server.start()
        try {
            block(ModelStoreConfig("http://127.0.0.1:${server.address.port}", "us-east-1", "models", CredentialMode.Anonymous, prefix = ""))
        } finally {
            server.stop(0)
        }
    }
}
