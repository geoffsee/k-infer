package org.gsio.kkt.runtime

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.runBlocking
import org.gsio.kkt.OpenAiImagesRequest
import org.gsio.kkt.OpenAiImagesResponse
import java.net.InetSocketAddress
import java.nio.file.Files
import java.nio.file.Path
import java.util.UUID
import java.util.concurrent.atomic.AtomicInteger
import kotlin.io.path.createTempDirectory
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

class OnDemandTritonTest {
    @Test
    fun versionedModelsFromSeparateRepositoriesServeConcurrently() =
        runBlocking {
            if (System.getenv("K_INFER_TEST_ON_DEMAND_METAL") != "true") {
                println("SKIP shared-server inference: set K_INFER_TEST_ON_DEMAND_METAL=true with a macOS Metal bundle")
                return@runBlocking
            }
            val fixtures = createTempDirectory("k-infer-on-demand")
            try {
                val startup = writeImageModel(fixtures.resolve("startup"))
                val other = writeImageModel(fixtures.resolve("other"))
                val triton =
                    assertNotNull(
                        TritonMetalService.tryCreateFromEnvironment(
                            explicitModelRepo = startup.toString(),
                            modelName = IMAGE_MODEL,
                        ),
                    )
                triton.use { service ->
                    assertFailsWith<IllegalStateException> {
                        val lease = assertNotNull(service.tryGenerationLease())
                        lease.use {
                            service.loadModel("missing", startup, lease) { _, _ -> null }
                        }
                    }
                    assertUnknownVersionFails(service, startup)
                    val primary = OpenAiImageGeneration("primary", 64, 64, 1, 1L, IMAGE_MODEL)
                    val secondary = primary.copy(prompt = "secondary", inferModelName = "$IMAGE_MODEL@v2")
                    coroutineScope {
                        val first = async { service.generateImage(prompt = primary.prompt, width = 64, height = 64, steps = 1) }
                        val second =
                            async {
                                val lease = assertNotNull(service.tryGenerationLease())
                                lease.use {
                                    val selected =
                                        service.loadModel(secondary.inferModelName, startup, lease) { id, version ->
                                            assertEquals(IMAGE_MODEL, id)
                                            assertEquals("v2", version)
                                            ProvisionedModel(other, id, "v2", "fixture")
                                        }
                                    assertEquals(secondary.inferModelName, selected.ref)
                                    assertTrue(selected.nativeName != service.modelName)
                                    assertSame(
                                        selected,
                                        service.loadModel(secondary.inferModelName, startup, lease) { _, _ ->
                                            error("An already loaded model should be reused without provisioning again")
                                        },
                                    )
                                    service.generateImageWithMetrics(secondary, selected, lease).pngBytes
                                }
                            }
                        assertTrue(first.await().isNotEmpty())
                        assertTrue(second.await().isNotEmpty())
                    }
                    assertTrue(service.status().modelReady)
                }
            } finally {
                fixtures.toFile().deleteRecursively()
            }
        }

    @Test
    fun namedMediaRequestDownloadsAndUsesTheExactArtifactVersion() =
        runBlocking<Unit> {
            if (System.getenv("K_INFER_TEST_ON_DEMAND_METAL") != "true") return@runBlocking
            checkNotNull(System.getenv(ModelCache.ROOT_ENV)) { "Set K_INFER_MODEL_CACHE to a temporary directory for this test" }
            val fixtures = createTempDirectory("k-infer-model-store")
            val repository = writeImageModel(fixtures.resolve("local"))
            val store = ImageArtifactStore(Files.readAllBytes(repository.resolve(IMAGE_MODEL).resolve("config.pbtxt")))
            try {
                val chat =
                    ChatService(
                        config =
                            RuntimeConfig(
                                initialBackend = PreferredBackend.TritonMetal,
                                initialModelName = IMAGE_MODEL,
                                initialModelRepositoryPath = repository.toString(),
                                modelStore = store.config,
                            ),
                        startMetalAsync = false,
                    )
                chat.use {
                    val api = OpenAiCompatService(chat)
                    val request = OpenAiImagesRequest(model = store.ref, prompt = "Versioned model", size = "64x64")
                    coroutineScope {
                        val first = async { api.images(request) }
                        val second = async { api.images(request) }
                        assertPng(first.await())
                        assertPng(second.await())
                    }
                    assertEquals(1, store.manifestDownloads.get())
                    val sameServer = assertNotNull(chat.metalOrNull())
                    assertPng(api.images(request.copy(model = IMAGE_MODEL)))
                    chat.withLocalModel(IMAGE_MODEL) { local ->
                        assertEquals(IMAGE_MODEL, local.ref)
                        assertTrue(local.model.nativeName != sameServer.modelName)
                    }
                    assertSame(sameServer, chat.metalOrNull())
                    assertEquals(IMAGE_MODEL, chat.config.snapshot().modelName)
                    assertEquals(null, chat.config.snapshot().modelVersion)
                }
            } finally {
                store.close()
                fixtures.toFile().deleteRecursively()
            }
        }

    private fun assertPng(response: OpenAiImagesResponse) {
        assertTrue(assertNotNull(response.data.single().b64Json).startsWith("iVBORw0KGgo"))
    }

    private suspend fun assertUnknownVersionFails(
        service: TritonMetalService,
        repository: Path,
    ) {
        val failure =
            assertFailsWith<IllegalStateException> {
                val lease = assertNotNull(service.tryGenerationLease())
                lease.use { service.loadModel("$IMAGE_MODEL@unknown", repository, lease) { _, _ -> null } }
            }
        assertTrue("version" in failure.message.orEmpty())
    }

    private fun writeImageModel(repository: Path): Path {
        val model = repository.resolve(IMAGE_MODEL)
        Files.createDirectories(model.resolve("1"))
        model.resolve("config.pbtxt").writeText(
            """
            name: "$IMAGE_MODEL"
            backend: "metal"
            max_batch_size: 0
            input [
              { name: "PROMPT" data_type: TYPE_STRING dims: [ 1 ] },
              { name: "WIDTH" data_type: TYPE_INT32 dims: [ 1 ] },
              { name: "HEIGHT" data_type: TYPE_INT32 dims: [ 1 ] },
              { name: "STEPS" data_type: TYPE_INT32 dims: [ 1 ] },
              { name: "SEED" data_type: TYPE_INT64 dims: [ 1 ] }
            ]
            output [
              { name: "IMAGE" data_type: TYPE_STRING dims: [ 1 ] },
              { name: "METRICS" data_type: TYPE_STRING dims: [ 1 ] }
            ]
            instance_group [ { count: 1 kind: KIND_CPU } ]
            parameters { key: "task" value: { string_value: "image" } }
            """.trimIndent(),
        )
        return repository
    }

    private class ImageArtifactStore(
        configBytes: ByteArray,
    ) : AutoCloseable {
        private val version = UUID.randomUUID().toString()
        val ref = "$IMAGE_MODEL@$version"
        private val prefix = "models/$IMAGE_MODEL/$version"
        private val files = mapOf("config.pbtxt" to configBytes, "1/fixture.txt" to byteArrayOf(0))
        private val manifest =
            modelJson
                .encodeToString(
                    ModelArtifactManifest(
                        modelId = IMAGE_MODEL,
                        version = version,
                        createdAt = "",
                        files = files.map { (key, data) -> ModelArtifactFile(key, data.size.toLong(), sha256(data)) },
                    ),
                ).encodeToByteArray()
        val manifestDownloads = AtomicInteger()
        private val server =
            HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).also {
                it.createContext("/") { exchange ->
                    exchange.use { call ->
                        val key = call.requestURI.path.removePrefix("/models/")
                        val body =
                            when {
                                "list-type=2" in call.requestURI.rawQuery.orEmpty() -> {
                                    (
                                        "<ListBucketResult><IsTruncated>false</IsTruncated>" +
                                            "<Contents><Key>$prefix/artifact.json</Key><Size>${manifest.size}</Size>" +
                                            "</Contents></ListBucketResult>"
                                    ).encodeToByteArray()
                                }

                                key == "$prefix/artifact.json" -> {
                                    manifest.also { manifestDownloads.incrementAndGet() }
                                }

                                key.startsWith("$prefix/files/") -> {
                                    files[key.removePrefix("$prefix/files/")]
                                }

                                else -> {
                                    null
                                }
                            }
                        call.sendResponseHeaders(if (body == null) 404 else 200, body?.size?.toLong() ?: -1)
                        body?.let { call.responseBody.write(it) }
                    }
                }
                it.start()
            }
        val config =
            ModelStoreConfig(
                endpointUrl = "http://127.0.0.1:${server.address.port}",
                region = "us-east-1",
                bucket = "models",
                credentialMode = CredentialMode.Anonymous,
            )

        override fun close() = server.stop(0)
    }

    private companion object {
        const val IMAGE_MODEL = "image-fixture"
    }
}
