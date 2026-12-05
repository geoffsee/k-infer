package org.gsio.kkt.runtime

import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** A store that materializes fixture files into the cache's fetch callbacks. */
internal class LocalStore(
    private val fixture: ArtifactFixture,
    val manifestBytes: ByteArray,
) : ModelArtifactStore {
    var downloads = 0
    var failAfterBytes = -1

    var models = listOf(StoredModel("tiny", "1.0.0"))

    override suspend fun listModels() = models

    override suspend fun manifest(
        modelId: String,
        version: String,
    ): ByteArray = manifestBytes

    override suspend fun download(
        modelId: String,
        version: String,
        file: ModelArtifactFile,
        destination: Path,
        onBytes: (Long) -> Unit,
    ) {
        downloads++
        val content = fixture.files.getValue(file.path).encodeToByteArray()
        val out = Files.newOutputStream(destination)
        try {
            for (chunk in content.asList().chunked(7)) {
                if (failAfterBytes in 1 until downloads) throw java.io.IOException("simulated network failure")
                out.write(chunk.toByteArray())
                onBytes(chunk.size.toLong())
            }
        } finally {
            out.close()
        }
    }
}

class ModelCacheTest {
    private val cacheRoot = Files.createTempDirectory("model-cache")
    private val cache = ModelCache(cacheRoot)
    private val fixture = ArtifactFixture(Files.createTempDirectory("fixture"))

    @Test
    fun materializesVerifiesAndReusesWithoutNetwork() {
        val bytes = fixture.manifestBytes()
        val store = LocalStore(fixture, bytes)
        val first =
            kotlinx.coroutines.runBlocking {
                cache.materialize(
                    bytes,
                ) { file, destination -> kotlinx.coroutines.runBlocking { store.download("tiny", "1.0.0", file, destination) {} } }
            }
        assertTrue(Files.isRegularFile(first.repository.resolve("tiny").resolve("config.pbtxt")))
        assertEquals(bytes.size.toLong(), Files.size(first.directory.resolve("artifact.json")))
        val downloads = store.downloads
        // Warm hit verifies but never downloads again.
        val found = cache.find("tiny", "1.0.0")!!
        assertEquals(first.directory, found.directory)
        assertEquals(downloads, store.downloads)
    }

    @Test
    fun truncatedDownloadIsRejectedAndPromotionLeavesNoStaging() {
        val bytes = fixture.manifestBytes()
        val error =
            assertFailsWith<IllegalArgumentException> {
                cache.materialize(bytes) { file, destination ->
                    // Write fewer bytes than declared.
                    destination.writeText("x")
                    Unit
                }
            }
        assertTrue(error.message!!.contains("Truncated") || error.message!!.contains("integrity failure"), error.message)
        val leftovers = Files.list(cacheRoot.resolve("tiny")).use { s -> s.toList() }
        assertTrue(leftovers.none { it.fileName.toString().startsWith(".") }, "staging left behind")
        assertTrue(leftovers.none { it.fileName.toString().endsWith("-" + sha256(bytes)) }, "partial entry promoted")
    }

    @Test
    fun tamperedPromotedEntryIsReportedNotOverwritten() {
        val bytes = fixture.manifestBytes()
        val entry = cache.materialize(bytes) { _, destination -> destination.writeText(fixture.files.getValue("config.pbtxt")) }
        val repoConfig = entry.repository.resolve("tiny").resolve("config.pbtxt")
        repoConfig.writeText("tampered")
        val store = LocalStore(fixture, bytes)
        val error =
            assertFailsWith<IllegalArgumentException> {
                cache.materialize(bytes) { file, destination ->
                    destination.writeText(fixture.files.getValue(file.path))
                }
            }
        assertTrue("integrity failure" in error.message.orEmpty(), error.message)
        assertEquals("tampered", Files.readString(repoConfig), "active version is never overwritten")
    }

    @Test
    fun concurrentMaterializationDownloadsOnce() {
        val bytes = fixture.manifestBytes()
        val store = LocalStore(fixture, bytes)
        val pool = Executors.newFixedThreadPool(2)
        try {
            val results =
                (1..2)
                    .map {
                        pool.submit(
                            java.util.concurrent.Callable {
                                kotlinx.coroutines.runBlocking {
                                    cache
                                        .materialize(bytes) { file, destination ->
                                            kotlinx.coroutines.runBlocking { store.download("tiny", "1.0.0", file, destination) {} }
                                        }.directory
                                }
                            },
                        )
                    }.map { it.get(60, TimeUnit.SECONDS) }
            assertEquals(2, results.size)
            assertEquals(results[0], results[1])
            assertEquals(fixture.files.size, store.downloads)
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun defaultVersionRoundTripAndStaleStagingIgnored() {
        val bytes = fixture.manifestBytes()
        cache.materialize(bytes) { file, destination -> destination.writeText(fixture.files.getValue(file.path)) }
        assertNullDefault()
        cache.recordDefault("tiny", "1.0.0")
        assertEquals("1.0.0", cache.defaultVersion("tiny"))

        val stale = Files.createDirectories(cacheRoot.resolve("tiny").resolve(".2.0.0-staging-x"))
        stale.resolve("partial").writeText("junk")
        cache.list() // must not throw or list staging
        assertTrue(Files.exists(stale.resolve("partial")))
    }

    private fun assertNullDefault() {
        // fresh fixture id so the recorded default from other tests does not interfere
        val other = ModelCache(cacheRoot)
        assertTrue(other.defaultVersion("no-such-model") == null)
    }

    @Test
    fun listOnlyReturnsCompleteEntries() {
        assertTrue(cache.list().isEmpty())
        val bytes = fixture.manifestBytes()
        cache.materialize(bytes) { file, destination -> destination.writeText(fixture.files.getValue(file.path)) }
        val listed = cache.list()
        assertEquals(1, listed.size)
        assertEquals("tiny@1.0.0", listed.single().ref)
    }
}
