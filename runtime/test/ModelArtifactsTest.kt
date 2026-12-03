package org.gsio.kkt.runtime

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

private fun fileSha(path: Path): String {
    val bytes = Files.readAllBytes(path)
    return java.security.MessageDigest
        .getInstance("SHA-256")
        .digest(bytes)
        .joinToString("") { "%02x".format(it) }
}

/** Builds a valid artifact tree and its manifest bytes. */
internal class ArtifactFixture(
    private val root: Path,
) {
    val config =
        """
        name: "tiny"
        backend: "metal"
        max_batch_size: 0
        """.trimIndent()

    val files = mutableMapOf("config.pbtxt" to config)
    private val hashes = mutableMapOf<String, String>()

    fun add(
        path: String,
        content: String,
    ) {
        files[path] = content
    }

    fun manifest(
        modelId: String = "tiny",
        version: String = "1.0.0",
    ): ModelArtifactManifest {
        val entries =
            files.entries.sortedBy { it.key }.map { (name, content) ->
                val hash =
                    hashes.getOrPut(name) {
                        java.security.MessageDigest
                            .getInstance("SHA-256")
                            .digest(content.encodeToByteArray())
                            .joinToString("") { "%02x".format(it) }
                    }
                ModelArtifactFile(path = name, size = content.encodeToByteArray().size.toLong(), sha256 = hash)
            }
        return ModelArtifactManifest(modelId = modelId, version = version, createdAt = "2026-01-01T00:00:00Z", files = entries)
    }

    fun manifestBytes(
        modelId: String = "tiny",
        version: String = "1.0.0",
    ): ByteArray =
        modelJson
            .encodeToString(
                ModelArtifactManifest.serializer(),
                manifest(modelId, version),
            ).encodeToByteArray()

    fun index(
        vararg versions: Pair<String, Boolean>,
        modelId: String = "tiny",
    ): ByteArray =
        modelJson
            .encodeToString(
                ModelIndex.serializer(),
                ModelIndex(models = listOf(ModelIndexEntry(modelId, versions.map { ModelIndexVersion(it.first, it.second) }))),
            ).encodeToByteArray()
}

class ModelArtifactsTest {
    private val dir = Files.createTempDirectory("artifacts")

    @Test
    fun parsesAndValidatesAWellFormedManifest() {
        val manifest = ArtifactFixture(dir).let { ModelArtifacts.parseManifest(it.manifestBytes()) }
        assertEquals("tiny", manifest.modelId)
        assertEquals("1.0.0", manifest.version)
        assertTrue(manifest.totalBytes > 0)
    }

    @Test
    fun rejectsUnknownFieldsMalformedJsonAndOversize() {
        val fixture = ArtifactFixture(dir)
        val bytes =
            fixture
                .manifestBytes()
                .decodeToString()
                .replace("createdAt", "created_at")
                .encodeToByteArray()
        assertFailsWith<RuntimeException> { ModelArtifacts.parseManifest(bytes) }
        assertFailsWith<RuntimeException> {
            ModelArtifacts.parseManifest("{not json".encodeToByteArray())
        }
        assertFailsWith<IllegalArgumentException> {
            ModelArtifacts.parseManifest(ByteArray(MAX_MODEL_MANIFEST_BYTES + 1))
        }
    }

    @Test
    fun rejectsUnsafeIdentifiersAndPaths() {
        val fixture = ArtifactFixture(dir)
        val bad =
            listOf(
                fixture.manifestBytes(modelId = "../escape"),
                fixture.manifestBytes(version = "a/b"),
                modelJson
                    .encodeToString(
                        ModelArtifactManifest.serializer(),
                        fixture.manifest().copy(files = listOf(ModelArtifactFile("/etc/passwd", 1, "a".repeat(64)))),
                    ).encodeToByteArray(),
            )
        bad.forEach { bytes ->
            val error = assertFailsWith<RuntimeException> { ModelArtifacts.parseManifest(bytes) }
            assertTrue(
                error.message.orEmpty().contains("Unsafe") || error.message.orEmpty().contains("config.pbtxt"),
                error.message,
            )
        }
    }

    @Test
    fun rejectsDuplicateFilesMissingConfigAndBadHashes() {
        val fixture = ArtifactFixture(dir)
        val duplicate =
            fixture.manifest().copy(
                files =
                    listOf(
                        ModelArtifactFile("config.pbtxt", 1, "0".repeat(64)),
                        ModelArtifactFile("config.pbtxt", 1, "0".repeat(64)),
                    ),
            )
        assertFailsWith<IllegalArgumentException> { duplicate.validate() }

        val noConfig = fixture.manifest().copy(files = listOf(ModelArtifactFile("weights.bin", 1, "0".repeat(64))))
        assertFailsWith<IllegalArgumentException> { noConfig.validate() }

        val badHash = fixture.manifest().copy(files = listOf(ModelArtifactFile("config.pbtxt", 1, "Z".repeat(64))))
        assertFailsWith<IllegalArgumentException> { badHash.validate() }
    }

    @Test
    fun indexResolvesExplicitAndDefaultVersionsWithoutGuessing() {
        val bytes = ArtifactFixture(dir).index("1.0.0" to false, "2.0.0" to true)
        val index = ModelArtifacts.parseIndex(bytes)
        assertEquals("2.0.0", index.resolveVersion("tiny", null))
        assertEquals("1.0.0", index.resolveVersion("tiny", "1.0.0"))
        val error = assertFailsWith<IllegalArgumentException> { index.resolveVersion("missing", null) }
        assertTrue("not in the model-store index" in error.message!!)
    }

    @Test
    fun indexRejectsAmbiguousDefaultsAndBadIds() {
        val ambiguous =
            ModelIndex(
                models =
                    listOf(
                        ModelIndexEntry("tiny", listOf(ModelIndexVersion("1", true), ModelIndexVersion("2", true))),
                    ),
            )
        assertFailsWith<IllegalArgumentException> { ambiguous.resolveVersion("tiny", null) }
        val unsafe = ModelIndex(models = listOf(ModelIndexEntry("../x", listOf(ModelIndexVersion("1", true)))))
        assertFailsWith<IllegalArgumentException> { unsafe.validate() }
    }

    @Test
    fun splitModelRefSeparatesVersion() {
        assertEquals("m" to null, splitModelRef("m"))
        assertEquals("m" to "1.0", splitModelRef("m@1.0"))
    }
}
