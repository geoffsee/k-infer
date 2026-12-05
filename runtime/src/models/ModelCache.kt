package org.gsio.kkt.runtime

import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.nio.file.Path
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING
import java.nio.file.StandardOpenOption.CREATE
import java.nio.file.StandardOpenOption.CREATE_NEW
import java.nio.file.StandardOpenOption.WRITE
import java.nio.file.attribute.PosixFilePermissions
import java.util.concurrent.ConcurrentHashMap

/**
 * Verified, immutable model cache. Layout:
 * `<root>/<modelId>/<version>-<manifestSha256>/{artifact.json, repo/<modelId>/...}`.
 * `repo/` is a self-contained Triton model repository.
 */
class ModelCache(
    root: Path,
) {
    val root: Path = canonical(root)

    data class Entry(
        val directory: Path,
        val manifest: ModelArtifactManifest,
        val manifestHash: String,
    ) {
        val repository: Path get() = directory.resolve("repo")
        val ref: String get() =
            if (manifest.metadata["source"] == manifest.modelId && manifest.createdAt.isEmpty()) {
                manifest.modelId
            } else {
                "${manifest.modelId}@${manifest.version}"
            }
    }

    companion object {
        const val ROOT_ENV = "K_INFER_MODEL_CACHE"
        private val locks = ConcurrentHashMap<Path, Any>()

        fun defaultRoot(env: Map<String, String> = System.getenv()): Path {
            val explicit = env[ROOT_ENV]?.takeIf { Path.of(it).isAbsolute }?.let { Path.of(it) }
            val xdg = env["XDG_CACHE_HOME"]?.takeIf { Path.of(it).isAbsolute }?.let { Path.of(it, "k-infer", "models") }
            val home = env["HOME"]?.takeIf { it.isNotBlank() } ?: System.getProperty("user.home")
            return explicit ?: xdg ?: Path.of(home, ".cache", "k-infer", "models")
        }

        private fun entryName(
            version: String,
            hash: String,
        ) = "$version-$hash"
    }

    /** Serialize raw downloads before their content hashes are available for the normal promotion lock. */
    internal fun loadSnapshot(
        model: StoredModel,
        fetch: () -> Entry,
    ): Entry {
        requireSafeModelSegment("id", model.id)
        val modelDir = root.resolve(model.id)
        privateDirectories(modelDir)
        val lockPath = modelDir.resolve(".snapshot.lock")
        synchronized(locks.computeIfAbsent(lockPath) { Any() }) {
            FileChannel.open(lockPath, CREATE, WRITE, NOFOLLOW_LINKS).use { channel ->
                channel.lock().use {
                    val known = model.version ?: defaultVersion(model.id)
                    val entry = known?.let { find(model.id, it) } ?: fetch()
                    if (model.version == null) recordDefault(model.id, entry.manifest.version)
                    return entry
                }
            }
        }
    }

    /** Returns a fully verified entry for an exact version, or null when not cached. */
    fun find(
        modelId: String,
        version: String,
    ): Entry? {
        requireSafeModelSegment("id", modelId)
        requireSafeModelSegment("version", version)
        val modelDir = root.resolve(modelId)
        if (!Files.isDirectory(modelDir, NOFOLLOW_LINKS)) return null
        val candidates = Files.list(modelDir).use { s -> s.filter { it.fileName.toString().startsWith("$version-") }.toList() }
        return candidates.firstNotNullOfOrNull { dir ->
            val bytes = readManifest(dir)
            val manifest = bytes?.let { runCatching { ModelArtifacts.parseManifest(it) }.getOrNull() }
            if (bytes != null && manifest?.modelId == modelId && manifest.version == version) {
                verify(dir, bytes, manifest)
                Entry(dir, manifest, sha256(bytes))
            } else {
                null
            }
        }
    }

    /** Cheap listing for health/model endpoints. Load always re-verifies through [find]. */
    fun list(): List<Entry> {
        if (!Files.isDirectory(root, NOFOLLOW_LINKS)) return emptyList()
        val models =
            Files.list(root).use { s ->
                s
                    .filter {
                        Files.isDirectory(it, NOFOLLOW_LINKS) &&
                            isSafeModelSegment(it.fileName.toString())
                    }.toList()
            }
        return models
            .flatMap { modelDir ->
                Files
                    .list(modelDir)
                    .use { s ->
                        s.filter { Files.isDirectory(it, NOFOLLOW_LINKS) && !it.fileName.toString().startsWith(".") }.toList()
                    }.mapNotNull { dir ->
                        val bytes = readManifest(dir) ?: return@mapNotNull null
                        val manifest = runCatching { ModelArtifacts.parseManifest(bytes) }.getOrNull() ?: return@mapNotNull null
                        val hash = sha256(bytes)
                        if (manifest.modelId != modelDir.fileName.toString() ||
                            dir.fileName.toString() != entryName(manifest.version, hash)
                        ) {
                            null
                        } else {
                            Entry(dir, manifest, hash)
                        }
                    }
            }.sortedBy { it.ref }
    }

    /** Last index default seen online, so an unversioned load can be served offline. */
    fun defaultVersion(modelId: String): String? {
        requireSafeModelSegment("id", modelId)
        val file = root.resolve(modelId).resolve("default-version")
        if (!Files.isRegularFile(file, NOFOLLOW_LINKS)) return null
        return Files.readString(file).trim().takeIf(::isSafeModelSegment)
    }

    fun recordDefault(
        modelId: String,
        version: String,
    ) {
        requireSafeModelSegment("version", version)
        val modelDir = root.resolve(modelId)
        privateDirectories(modelDir)
        val tmp = Files.createTempFile(modelDir, ".default-", ".tmp")
        Files.writeString(tmp, version)
        Files.move(tmp, modelDir.resolve("default-version"), ATOMIC_MOVE, REPLACE_EXISTING)
    }

    /**
     * Materializes [manifestBytes] by calling [fetch] for each file into a private staging tree,
     * verifies everything, then atomically promotes it. Existing entries are verified, never replaced.
     */
    fun materialize(
        manifestBytes: ByteArray,
        fetch: (ModelArtifactFile, Path) -> Unit,
    ): Entry {
        val manifest = ModelArtifacts.parseManifest(manifestBytes)
        val hash = sha256(manifestBytes)
        val modelDir = root.resolve(manifest.modelId)
        privateDirectories(modelDir)
        // One JVM monitor per root: FileChannel locks are per-process and overlap within a JVM.
        synchronized(locks.computeIfAbsent(root) { Any() }) {
            val lockPath = root.resolve("models.lock")
            require(!Files.isSymbolicLink(lockPath)) { "Model cache lock is a symlink" }
            FileChannel.open(lockPath, CREATE, WRITE, NOFOLLOW_LINKS).use { channel ->
                channel.lock().use {
                    val destination = modelDir.resolve(entryName(manifest.version, hash))
                    if (Files.exists(destination, NOFOLLOW_LINKS)) {
                        verify(destination, manifestBytes, manifest)
                        return Entry(destination, manifest, hash)
                    }
                    val staging =
                        Files.createTempDirectory(
                            modelDir,
                            ".${manifest.version}-staging-",
                            PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rwx------")),
                        )
                    try {
                        val repo = staging.resolve("repo").resolve(manifest.modelId)
                        manifest.files.forEach { file ->
                            val path = repo.resolve(safeModelPath(file.path))
                            Files.createDirectories(path.parent)
                            fetch(file, path)
                            Files.setPosixFilePermissions(path, PosixFilePermissions.fromString("rw-------"))
                        }
                        Files.write(staging.resolve(MODEL_MANIFEST_NAME), manifestBytes, CREATE_NEW, WRITE)
                        verify(staging, manifestBytes, manifest)
                        Files.move(staging, destination, ATOMIC_MOVE)
                    } finally {
                        // Only this invocation's staging tree is ever deleted.
                        if (Files.exists(staging, NOFOLLOW_LINKS)) {
                            Files.walk(staging).use { s ->
                                s.sorted(Comparator.reverseOrder()).forEach { Files.delete(it) }
                            }
                        }
                    }
                    return Entry(destination, manifest, hash)
                }
            }
        }
    }

    private fun readManifest(dir: Path): ByteArray? {
        val file = dir.resolve(MODEL_MANIFEST_NAME)
        if (!Files.isRegularFile(file, NOFOLLOW_LINKS) || Files.size(file) > MAX_MODEL_MANIFEST_BYTES) return null
        return Files.readAllBytes(file)
    }

    private fun verify(
        dir: Path,
        manifestBytes: ByteArray,
        manifest: ModelArtifactManifest,
    ) {
        require(Files.isDirectory(dir, NOFOLLOW_LINKS)) { "Model cache entry is missing or a symlink: $dir" }
        val manifestFile = dir.resolve(MODEL_MANIFEST_NAME)
        require(Files.isRegularFile(manifestFile, NOFOLLOW_LINKS) && fileSha256(manifestFile) == sha256(manifestBytes)) {
            "Corrupt cached model manifest in $dir; active versions are not overwritten"
        }
        val repo = dir.resolve("repo").resolve(manifest.modelId)
        manifest.files.forEach { file ->
            var path = dir
            (listOf("repo", manifest.modelId) + file.path.split('/')).forEach { part ->
                path = path.resolve(part)
                require(!Files.isSymbolicLink(path)) { "Model cache symlink rejected: ${file.path}" }
            }
            require(Files.isRegularFile(path, NOFOLLOW_LINKS) && Files.size(path) == file.size && fileSha256(path) == file.sha256) {
                "Model cache integrity failure: ${manifest.modelId}@${manifest.version} ${file.path}. " +
                    "The entry is left untouched; remove it manually or use a new cache root."
            }
        }
        // buildSet: Path is Iterable<Path>, so `set + path` would splat it into components.
        val expected =
            buildSet {
                manifest.files.forEach { add(repo.resolve(it.path)) }
                add(manifestFile)
            }
        Files.walk(dir).use { s ->
            s.filter { !Files.isDirectory(it, NOFOLLOW_LINKS) }.forEach {
                require(it in expected) { "Unexpected file in model cache entry: $it" }
            }
        }
    }

    private fun privateDirectories(path: Path) {
        var current = path.root
        path.forEach { part ->
            current = current.resolve(part)
            if (!Files.exists(current, NOFOLLOW_LINKS)) {
                try {
                    Files.createDirectory(current, PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rwx------")))
                } catch (_: java.nio.file.FileAlreadyExistsException) {
                }
            }
            require(Files.isDirectory(current, NOFOLLOW_LINKS)) { "Unsafe model cache directory: $current" }
        }
    }
}
