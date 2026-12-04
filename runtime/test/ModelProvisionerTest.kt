package org.gsio.kkt.runtime

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ModelProvisionerTest {
    private val cacheRoot = Files.createTempDirectory("provisioner-cache")
    private val cache = ModelCache(cacheRoot)
    private val fixture = ArtifactFixture(Files.createTempDirectory("fixture"))
    private val manifestBytes = fixture.manifestBytes()
    private val store = LocalStore(fixture, manifestBytes)

    private val anonymous = ModelStoreConfig("http://store.example:9000", "us-east-1", "models", CredentialMode.Anonymous)

    private fun provisioner(
        configured: ModelStoreConfig? = anonymous,
        open: (ModelStoreConfig) -> ModelArtifactStore = { store },
    ) = ModelProvisioner(configured, cache, open)

    private fun localRepository(): Path = Files.createTempDirectory("local-repo")

    @Test
    fun localRepositoryWinsWithoutNetwork() {
        val repo = localRepository()
        Files.createDirectories(repo.resolve("chat-model"))
        repo.resolve("chat-model").resolve("config.pbtxt").writeText("name: \"chat-model\"")
        val result = provisioner().provision(repo, "chat-model", null, allowDownload = true)
        assertNull(result, "an unversioned local model never consults the store")
        assertEquals(0, store.downloads)
    }

    @Test
    fun unversionedUnknownModelWithoutStoreFallsBackToLocalLoadPath() {
        // No store: provisioning stays out of the way; the local load path reports the failure.
        assertNull(provisioner(configured = null).provision(localRepository(), "missing", null, allowDownload = true))
        assertEquals(0, store.downloads)
    }

    @Test
    fun modelMissingFromBucketIsRejectedActionably() {
        val other = ArtifactFixture(Files.createTempDirectory("fixture2"))
        val absent = LocalStore(other, other.manifestBytes())
        val config = ModelStoreConfig("http://store.example:9000", "us-east-1", "models", CredentialMode.Anonymous)
        val error =
            assertFailsWith<IllegalArgumentException> {
                provisioner(configured = config, open = { absent }).provision(localRepository(), "ghost", null, allowDownload = true)
            }
        assertTrue("No published artifact" in error.message.orEmpty(), error.message)
    }

    @Test
    fun versionedSelectionDownloadsRemoteInsteadOfSubstitutingLocal() {
        val repo = localRepository()
        Files.createDirectories(repo.resolve("tiny"))
        repo.resolve("tiny").resolve("config.pbtxt").writeText("name: \"tiny\"")
        // A version was requested explicitly: the remote artifact is used, not the local directory.
        val result = provisioner().provision(repo, "tiny", "1.0.0", allowDownload = true)!!
        assertTrue(result.repository.startsWith(cache.root.toRealPath().resolve("tiny")), result.repository.toString())
    }

    @Test
    fun downloadsVerifiesAndCachesThenReusesOffline() {
        val result = provisioner().provision(localRepository(), "tiny", "1.0.0", allowDownload = true)!!
        assertEquals("tiny", result.modelName)
        assertEquals("1.0.0", result.version)
        assertTrue(Files.isRegularFile(result.repository.resolve("tiny").resolve("config.pbtxt")))
        val downloadsAfterFirst = store.downloads

        val offline = provisioner().provision(localRepository(), "tiny", "1.0.0", allowDownload = false)!!
        assertEquals(result.repository.toRealPath(), offline.repository.toRealPath())
        assertEquals(downloadsAfterFirst, store.downloads)
    }

    @Test
    fun unversionedUncachedWithStoreRequiresExplicitLoadAtStartup() {
        val error =
            assertFailsWith<IllegalStateException> {
                provisioner().provision(localRepository(), "tiny", null, allowDownload = false)
            }
        assertTrue("/settings" in error.message.orEmpty(), error.message)
    }

    @Test
    fun unversionedUsesTheOnlyPublishedVersionThenReusesCache() {
        val first = provisioner().provision(localRepository(), "tiny", null, allowDownload = true)!!
        assertEquals("1.0.0", first.version)
        // Offline unversioned load now resolves through the recorded default without the store.
        val offline =
            provisioner(configured = null, open = { error("store must not be opened") })
                .provision(localRepository(), "tiny", null, allowDownload = false)!!
        assertEquals(first.manifestHash, offline.manifestHash)
    }

    @Test
    fun ambiguousVersionsRequireExplicitSelection() {
        store.models = listOf(StoredModel("tiny", "1"), StoredModel("tiny", "2"))
        val error =
            assertFailsWith<IllegalArgumentException> {
                provisioner().provision(localRepository(), "tiny", null, allowDownload = true)
            }
        assertTrue("select a version" in error.message.orEmpty())
    }

    @Test
    fun startupLoadDoesNotDownloadUncachedModels() {
        val error =
            assertFailsWith<IllegalStateException> {
                provisioner().provision(localRepository(), "tiny", "1.0.0", allowDownload = false)
            }
        assertTrue("/settings" in error.message.orEmpty(), error.message)
    }
}
