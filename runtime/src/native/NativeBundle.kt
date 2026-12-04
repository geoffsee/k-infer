package org.gsio.kkt.runtime

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.InputStream
import java.io.OutputStream
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.nio.file.Path
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardOpenOption.CREATE_NEW
import java.nio.file.StandardOpenOption.WRITE
import java.nio.file.attribute.PosixFilePermissions
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

internal const val NATIVE_TRITON_VERSION = "2.71.0-1.5.15-LOCAL"
internal const val NATIVE_JAVACPP_VERSION = "1.5.15-SNAPSHOT"

private const val NATIVE_MANIFEST_SCHEMA = 1

private const val MAX_MANIFEST_BYTES = 1024 * 1024

private const val MAX_PROBE_BYTES = 64L * 1024 * 1024

private const val COPY_BUFFER_BYTES = 64 * 1024

private const val MAX_BUNDLE_ENTRIES = 4096

private const val MAX_BUNDLE_PATH_LENGTH = 240

private const val MAX_BUNDLE_VERSION_LENGTH = 100

private const val SHA256_HEX_LENGTH = 64

private const val PROBE_TIMEOUT_SECONDS = 15L

private const val MAX_PROBE_OUTPUT_BYTES = 4096

private const val CUDA_PROBE_FIELD_COUNT = 3

private const val OWNER_ONLY_EXEC_MODE = "rwx------"

private const val OWNER_ONLY_FILE_MODE = "rw-------"

internal enum class NativePlatform(
    val id: String,
    val backend: String,
) {
    Metal("macos-arm64-metal", "metal"),
    Cuda("linux-arm64-cuda-sm121", "cuda"),
    ;

    companion object {
        fun detect(
            os: String = System.getProperty("os.name"),
            arch: String = System.getProperty("os.arch"),
        ): NativePlatform {
            require(arch.lowercase() in setOf("arm64", "aarch64")) { "Local inference requires Arm64, found $arch" }
            return when (os.lowercase()) {
                "mac os x", "macos", "darwin" -> Metal
                "linux" -> Cuda
                else -> error("Unsupported local inference OS: $os. Select echo or a cloud backend.")
            }
        }
    }
}

@Serializable
internal data class NativeFile(
    val path: String,
    val sha256: String,
    val size: Long,
    val executable: Boolean = false,
)

@Serializable
internal data class NativeComponent(
    val name: String,
    val version: String,
    val provenance: String,
    val licenses: List<String>,
)

@Serializable
internal data class NativeManifest(
    val schema: Int,
    val version: String,
    val platform: String,
    val minimumOs: String,
    val minimumDriver: Int = 0,
    val gpu: String,
    val tritonVersion: String,
    val javacppVersion: String,
    val files: List<NativeFile>,
    val components: List<NativeComponent>,
    val loadOrder: List<String>,
    val probe: String = "bin/k-infer-probe",
    val releaseApproved: Boolean = false,
) {
    fun validate(target: NativePlatform) {
        validateIdentity(target)
        validateEntries()
        validateLoadOrder(target)
        validateComponents()
    }

    private fun validateIdentity(target: NativePlatform) {
        require(schema == NATIVE_MANIFEST_SCHEMA && platform == target.id) { "Incompatible native bundle schema/platform" }
        require(version.matches(Regex("[A-Za-z0-9._-]{1,$MAX_BUNDLE_VERSION_LENGTH}"))) { "Invalid bundle version" }
        require(tritonVersion == NATIVE_TRITON_VERSION && javacppVersion == NATIVE_JAVACPP_VERSION) {
            "Bundle JVM/JNI versions mismatch: expected $NATIVE_TRITON_VERSION / $NATIVE_JAVACPP_VERSION"
        }
        require(minimumOs.matches(Regex("[0-9]+(\\.[0-9]+){1,2}"))) { "Missing OS/ABI baseline" }
        require(gpu == if (target == NativePlatform.Metal) "metal" else "sm_121") { "Unsupported bundle GPU variant" }
    }

    private fun validateEntries() {
        require(
            files.isNotEmpty() && files.size <= MAX_BUNDLE_ENTRIES &&
                files.map { it.path }.distinct().size == files.size,
        ) {
            "Invalid or duplicate bundle entries"
        }
        var total = 0L
        files.forEach {
            safeNativePath(it.path)
            require(it.sha256.matches(Regex("[0-9a-f]{$SHA256_HEX_LENGTH}")) && it.size in 0..MAX_NATIVE_BYTES) {
                "Invalid file metadata: ${it.path}"
            }
            total = Math.addExact(total, it.size)
        }
        require(total <= MAX_NATIVE_BYTES) { "Native bundle exceeds extraction limit" }
    }

    private fun validateLoadOrder(target: NativePlatform) {
        val paths = files.map { it.path }.toSet()
        require(probe in paths && files.first { it.path == probe }.executable) { "Missing native GPU probe" }
        require(loadOrder.isNotEmpty() && loadOrder.distinct().size == loadOrder.size && loadOrder.all { it in paths }) {
            "Invalid native load order"
        }
        val suffix = if (target == NativePlatform.Metal) "dylib" else "so"
        require(
            listOf("lib/libjnijavacpp.$suffix", "lib/libjnitritonserver.$suffix", "lib/libtritonserver.$suffix").all { it in loadOrder },
        ) {
            "Incomplete JNI/Triton stack"
        }
        require("backends/${target.backend}/libtriton_${target.backend}.so" in paths) { "Missing ${target.backend} backend" }
    }

    private fun validateComponents() {
        val paths = files.map { it.path }.toSet()
        require(
            components.isNotEmpty() &&
                components.all { c ->
                    c.name.isNotBlank() && c.version.isNotBlank() && c.provenance.isNotBlank() &&
                        c.licenses.isNotEmpty() && c.licenses.all { it in paths && it.startsWith("licenses/") }
                },
        ) { "Missing component provenance or license/notice files" }
    }
}

internal const val MAX_NATIVE_BYTES = 2L * 1024 * 1024 * 1024
internal val nativeJson = Json { ignoreUnknownKeys = false }

/**
 * Resolves symlinks in the existing part of a user- or system-chosen location (for example macOS /var).
 * Everything created or verified beneath it must not be a symlink.
 */
internal fun canonical(path: Path): Path {
    val absolute = path.toAbsolutePath().normalize()
    var existing = absolute
    while (!Files.exists(existing) && existing.parent != null) {
        existing = existing.parent
    }
    // resolve() of the empty relative path returns the receiver, so an existing path stays as-is.
    return if (Files.exists(existing)) existing.toRealPath().resolve(existing.relativize(absolute)) else absolute
}

internal fun safeNativePath(value: String): Path {
    require(
        value.isNotBlank() && value.length <= MAX_BUNDLE_PATH_LENGTH && !value.contains('\\') && !value.contains(':') &&
            !value.contains('\u0000') && !value.startsWith('/') &&
            value.split('/').all { it.isNotEmpty() && it != "." && it != ".." },
    ) { "Unsafe native bundle path: $value" }
    return Path.of(value)
}

internal fun sha256(bytes: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

internal fun fileSha256(path: Path): String {
    val digest = MessageDigest.getInstance("SHA-256")
    Files.newInputStream(path).use { input ->
        val buffer = ByteArray(COPY_BUFFER_BYTES)
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}

/** Resources are individual files, not archives. No archive symlink metadata is ever applied. */
internal interface NativeResources {
    fun open(path: String): InputStream?
}

internal class BundleCache(
    private val root: Path,
    private val resources: NativeResources,
) {
    companion object {
        private val locks = ConcurrentHashMap<Path, Any>()
    }

    fun provision(
        manifestBytes: ByteArray,
        target: NativePlatform,
    ): Pair<Path, NativeManifest> {
        val manifest = decodeManifest(manifestBytes, target)
        val key = "${manifest.version}-${sha256(manifestBytes)}"
        val platformRoot = canonical(root).resolve(target.id)
        synchronized(locks.computeIfAbsent(platformRoot) { Any() }) {
            privateDirectories(platformRoot)
            val lockPath = platformRoot.resolve("$key.lock")
            require(!Files.isSymbolicLink(lockPath)) { "Native cache lock is a symlink" }
            FileChannel.open(lockPath, java.nio.file.StandardOpenOption.CREATE, WRITE, NOFOLLOW_LINKS).use { channel ->
                channel.lock().use {
                    val destination = platformRoot.resolve(key)
                    if (Files.exists(destination, NOFOLLOW_LINKS)) {
                        reuseCached(destination, manifest, manifestBytes)
                    } else {
                        promote(destination, manifest, manifestBytes, target)
                    }
                    return destination to manifest
                }
            }
        }
    }

    private fun decodeManifest(
        manifestBytes: ByteArray,
        target: NativePlatform,
    ): NativeManifest {
        require(manifestBytes.size <= MAX_MANIFEST_BYTES) { "Native manifest exceeds size limit" }
        val manifest = nativeJson.decodeFromString<NativeManifest>(manifestBytes.decodeToString())
        manifest.validate(target)
        return manifest
    }

    private fun reuseCached(
        destination: Path,
        manifest: NativeManifest,
        manifestBytes: ByteArray,
    ) {
        require(
            Files.isRegularFile(destination.resolve("manifest.json"), NOFOLLOW_LINKS) &&
                fileSha256(destination.resolve("manifest.json")) == sha256(manifestBytes),
        ) { "Corrupt cached manifest; active versions are not overwritten" }
        verify(destination, manifest)
    }

    /** Extracts into a private staging tree and promotes it with a single atomic move. */
    private fun promote(
        destination: Path,
        manifest: NativeManifest,
        manifestBytes: ByteArray,
        target: NativePlatform,
    ) {
        val staging =
            Files.createTempDirectory(
                destination.parent,
                ".${destination.fileName}-staging-",
                PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString(OWNER_ONLY_EXEC_MODE)),
            )
        try {
            manifest.files.forEach { entry -> extract(staging, entry, target) }
            Files.write(staging.resolve("manifest.json"), manifestBytes, CREATE_NEW, WRITE)
            verify(staging, manifest)
            Files.move(staging, destination, ATOMIC_MOVE)
        } finally {
            // Only delete this invocation's staging tree, never a promoted/active cache.
            deleteTree(staging)
        }
    }

    private fun deleteTree(staging: Path) {
        if (!Files.exists(staging, NOFOLLOW_LINKS)) return
        Files.walk(staging).use { stream ->
            stream.sorted(Comparator.reverseOrder()).forEach { Files.delete(it) }
        }
    }

    private fun extract(
        staging: Path,
        entry: NativeFile,
        target: NativePlatform,
    ) {
        val path = staging.resolve(safeNativePath(entry.path))
        Files.createDirectories(path.parent)
        val input =
            resources.open("native/${target.id}/${entry.path}")
                ?: error(
                    "Bundled dependency missing: ${entry.path}. Rebuild the selected distribution; no system fallback.",
                )
        input.use { source ->
            Files.newOutputStream(path, CREATE_NEW, WRITE).use { output -> copyEntry(source, output, entry) }
        }
        Files.setPosixFilePermissions(
            path,
            PosixFilePermissions.fromString(if (entry.executable) OWNER_ONLY_EXEC_MODE else OWNER_ONLY_FILE_MODE),
        )
    }

    /** Streams one entry, failing before the declared size is exceeded or before it is reached. */
    private fun copyEntry(
        source: InputStream,
        output: OutputStream,
        entry: NativeFile,
    ) {
        val buffer = ByteArray(COPY_BUFFER_BYTES)
        var written = 0L
        while (true) {
            val count = source.read(buffer)
            if (count < 0) break
            written += count
            require(written <= entry.size) { "Oversized native entry: ${entry.path}" }
            output.write(buffer, 0, count)
        }
        require(written == entry.size) { "Truncated native entry: ${entry.path}" }
    }

    /** Extracts and verifies only the probe, so incompatible hosts never unpack the full bundle. */
    fun <T> withProbe(
        manifestBytes: ByteArray,
        target: NativePlatform,
        block: (Path, NativeManifest) -> T,
    ): T {
        val manifest = decodeManifest(manifestBytes, target)
        val platformRoot = canonical(root).resolve(target.id)
        privateDirectories(platformRoot)
        val entry = manifest.files.first { it.path == manifest.probe }
        require(entry.size <= MAX_PROBE_BYTES) { "Native probe exceeds size limit" }
        val staging =
            Files.createTempDirectory(
                platformRoot,
                ".probe-",
                PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString(OWNER_ONLY_EXEC_MODE)),
            )
        try {
            val path = staging.resolve(safeNativePath(entry.path))
            Files.createDirectories(path.parent)
            val input =
                resources.open("native/${target.id}/${entry.path}")
                    ?: error("Bundled dependency missing: ${entry.path}. Rebuild the selected distribution; no system fallback.")
            input.use { source ->
                val bytes = source.readNBytes((entry.size + 1).toInt())
                require(bytes.size.toLong() == entry.size) { "Truncated or oversized native entry: ${entry.path}" }
                Files.write(path, bytes, CREATE_NEW, WRITE)
            }
            require(fileSha256(path) == entry.sha256) { "Native bundle integrity failure: ${entry.path}" }
            Files.setPosixFilePermissions(path, PosixFilePermissions.fromString(OWNER_ONLY_EXEC_MODE))
            return block(staging, manifest)
        } finally {
            deleteTree(staging)
        }
    }

    private fun privateDirectories(path: Path) {
        var current = path.root
        path.forEach { part ->
            current = current.resolve(part)
            if (Files.exists(current, NOFOLLOW_LINKS)) {
                require(Files.isDirectory(current, NOFOLLOW_LINKS)) { "Unsafe native cache directory: $current" }
            } else {
                try {
                    Files.createDirectory(
                        current,
                        PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString(OWNER_ONLY_EXEC_MODE)),
                    )
                } catch (_: java.nio.file.FileAlreadyExistsException) {
                    require(Files.isDirectory(current, NOFOLLOW_LINKS)) { "Unsafe native cache directory: $current" }
                }
            }
        }
    }

    fun verify(
        directory: Path,
        manifest: NativeManifest,
    ) {
        require(Files.isDirectory(directory, NOFOLLOW_LINKS)) { "Native bundle directory is missing or a symlink" }
        manifest.files.forEach { entry ->
            var path = directory
            safeNativePath(entry.path).forEach { part ->
                path = path.resolve(part)
                require(!Files.isSymbolicLink(path)) { "Native bundle symlink rejected: ${entry.path}" }
            }
            require(
                Files.isRegularFile(path, NOFOLLOW_LINKS) && Files.size(path) == entry.size &&
                    fileSha256(path) == entry.sha256,
            ) {
                "Native bundle integrity failure: ${entry.path}. Use a new bundle version/cache location; " +
                    "active versions are never overwritten."
            }
            require(!entry.executable || Files.isExecutable(path)) { "Native probe is not executable" }
        }
        val expected = manifest.files.map { it.path }.toSet() + "manifest.json"
        Files.walk(directory).use { stream ->
            stream.filter { !Files.isDirectory(it, NOFOLLOW_LINKS) }.forEach {
                require(
                    directory.relativize(it).toString() in expected && !Files.isSymbolicLink(it),
                ) { "Unexpected native bundle file: $it" }
            }
        }
    }
}

internal data class NativeInstallation(
    val root: Path,
    val backends: Path,
    val manifest: NativeManifest,
)

internal class NativeProvisioner(
    private val env: Map<String, String> = System.getenv(),
    private val platform: () -> NativePlatform = { NativePlatform.detect() },
    private val resources: NativeResources =
        object : NativeResources {
            override fun open(path: String): InputStream? = NativeProvisioner::class.java.classLoader.getResourceAsStream(path)
        },
    private val cacheRoot: Path? = null,
    private val probe: (Path, NativeManifest, NativePlatform) -> Unit = ::runNativeProbe,
) {
    companion object {
        private val memo = HashMap<List<String?>, Result<NativeInstallation>>()

        /**
         * One provisioning result per override combination per JVM. Availability checks reuse failures;
         * explicit load requests pass [retry] so they report the current failure rather than a stale one.
         */
        fun shared(
            explicitBackend: String? = System.getenv("TRITON_BACKEND_DIR"),
            retry: Boolean = false,
        ): NativeInstallation {
            val env = System.getenv()
            val key = listOf(env["TRITON_HOME"], env["TRITON_RUNTIME_DIR"], env["XDG_CACHE_HOME"], explicitBackend)
            synchronized(memo) {
                val cached = memo[key]
                if (cached != null && (cached.isSuccess || !retry)) return cached.getOrThrow()
                val result = runCatching { NativeProvisioner().provision(explicitBackend) }
                memo[key] = result
                return result.getOrThrow()
            }
        }

        /** The already-selected installation that owns [backends], or a fresh default selection. */
        fun forBackends(backends: Path): NativeInstallation {
            val normalized = backends.toAbsolutePath().normalize()
            synchronized(memo) {
                memo.values
                    .mapNotNull { it.getOrNull() }
                    .firstOrNull { it.backends.toAbsolutePath().normalize() == normalized }
                    ?.let { return it }
            }
            val installation = shared(retry = true)
            require(installation.backends.toAbsolutePath().normalize() == normalized) {
                "Backend directory $normalized is not part of the selected native installation (${installation.backends})"
            }
            return installation
        }
    }

    fun provision(explicitBackend: String? = env["TRITON_BACKEND_DIR"]): NativeInstallation {
        val target = platform()
        val home = explicitEnvPath("TRITON_HOME")
        val runtime = explicitEnvPath("TRITON_RUNTIME_DIR") ?: home
        require(explicitBackend == null || explicitBackend.isNotBlank()) { "TRITON_BACKEND_DIR is explicitly set but empty" }
        val backend = explicitBackend?.let { canonical(Path.of(it)) }
        require(runtime != null || backend == null) {
            "TRITON_BACKEND_DIR requires TRITON_RUNTIME_DIR or TRITON_HOME to select JNI/runtime explicitly"
        }
        val cache = BundleCache(cacheRoot ?: defaultCache(target), resources)
        val (directory, manifest) =
            if (runtime != null) {
                explicitRuntime(runtime, home, target, cache)
            } else {
                embeddedRuntime(target, cache)
            }
        val backends = backend ?: home?.resolve("backends") ?: directory.resolve("backends")
        require(
            Files.isDirectory(backends, NOFOLLOW_LINKS) &&
                Files.isRegularFile(backends.resolve("${target.backend}/libtriton_${target.backend}.so"), NOFOLLOW_LINKS),
        ) {
            "Invalid explicit/selected backend directory: $backends"
        }
        return NativeInstallation(directory, backends, manifest)
    }

    private fun explicitEnvPath(name: String): Path? =
        env[name]?.let {
            require(it.isNotBlank()) { "$name is explicitly set but empty" }
            canonical(Path.of(it))
        }

    /** An operator-supplied bundle is verified and probed in place; the cache is never consulted. */
    private fun explicitRuntime(
        runtime: Path,
        home: Path?,
        target: NativePlatform,
        cache: BundleCache,
    ): Pair<Path, NativeManifest> {
        if (home != null) require(Files.isDirectory(home, NOFOLLOW_LINKS)) { "Invalid explicit TRITON_HOME: $home" }
        require(Files.isRegularFile(runtime.resolve("manifest.json"), NOFOLLOW_LINKS)) {
            "Invalid explicit native runtime: $runtime. " +
                "Supply a verified bundle with manifest.json using TRITON_RUNTIME_DIR."
        }
        val bytes = Files.newInputStream(runtime.resolve("manifest.json")).use { it.readNBytes(MAX_MANIFEST_BYTES + 1) }
        require(bytes.size <= MAX_MANIFEST_BYTES) { "Oversized explicit native manifest" }
        val manifest = nativeJson.decodeFromString<NativeManifest>(bytes.decodeToString())
        manifest.validate(target)
        cache.verify(runtime, manifest)
        probe(runtime, manifest, target)
        return runtime to manifest
    }

    private fun embeddedRuntime(
        target: NativePlatform,
        cache: BundleCache,
    ): Pair<Path, NativeManifest> {
        val bytes =
            resources.open("native/${target.id}/manifest.json")?.use { it.readNBytes(MAX_MANIFEST_BYTES + 1) }
                ?: error(
                    "No bundled native distribution for ${target.id}. Package one or set TRITON_RUNTIME_DIR. " +
                        "No system Triton installation is searched.",
                )
        cache.withProbe(bytes, target) { dir, manifest -> probe(dir, manifest, target) }
        return cache.provision(bytes, target)
    }

    private fun defaultCache(target: NativePlatform): Path {
        val home = Path.of(System.getProperty("user.home"))
        return if (target == NativePlatform.Metal) {
            home.resolve("Library/Caches/k-infer/native")
        } else {
            env["XDG_CACHE_HOME"]?.takeIf { Path.of(it).isAbsolute }?.let { Path.of(it).resolve("k-infer/native") }
                ?: home.resolve(".cache/k-infer/native")
        }
    }
}

internal fun versionAtLeast(
    actual: String,
    minimum: String,
): Boolean {
    val a = actual.split('.').map { it.toIntOrNull() ?: -1 }
    val b = minimum.split('.').map { it.toIntOrNull() ?: -1 }
    for (i in 0 until maxOf(a.size, b.size)) {
        val x = a.getOrElse(i) { 0 }
        val y = b.getOrElse(i) { 0 }
        if (x != y) return x > y
    }
    return true
}

internal fun validateGpu(
    result: String,
    manifest: NativeManifest,
    target: NativePlatform,
) {
    val fields = result.trim().split(' ')
    if (target == NativePlatform.Metal) {
        require(fields == listOf("metal", "1")) { "Metal device is unavailable: $result" }
    } else {
        require(
            fields.size == CUDA_PROBE_FIELD_COUNT && fields[0] == "cuda" && fields[2] == "121" &&
                (fields[1].toIntOrNull() ?: 0) >= manifest.minimumDriver,
        ) {
            "CUDA requires a compatible driver >= ${manifest.minimumDriver} and GB10/sm_121 device: $result"
        }
    }
}

internal fun runNativeProbe(
    root: Path,
    manifest: NativeManifest,
    target: NativePlatform,
) {
    if (target == NativePlatform.Metal) {
        require(versionAtLeast(System.getProperty("os.version"), manifest.minimumOs)) {
            "Native bundle requires macOS >= ${manifest.minimumOs}"
        }
    }
    val process =
        ProcessBuilder(root.resolve(safeNativePath(manifest.probe)).toString())
            .redirectErrorStream(true)
            .apply {
                environment().keys.removeAll { it.startsWith("DYLD_") || it == "LD_PRELOAD" || it == "LD_LIBRARY_PATH" }
            }.start()
    try {
        require(process.waitFor(PROBE_TIMEOUT_SECONDS, TimeUnit.SECONDS)) { "Native GPU probe timed out" }
        val output = process.inputStream.readNBytes(MAX_PROBE_OUTPUT_BYTES + 1)
        require(output.size <= MAX_PROBE_OUTPUT_BYTES && process.exitValue() == 0) {
            "Native GPU/ABI probe failed: ${output.decodeToString()}"
        }
        val lines = output.decodeToString().trim().lines()
        if (target == NativePlatform.Cuda) {
            require(
                lines.size == 2 && lines[0].startsWith("glibc ") &&
                    versionAtLeast(lines[0].removePrefix("glibc "), manifest.minimumOs),
            ) { "Native bundle requires glibc >= ${manifest.minimumOs}" }
        }
        validateGpu(lines.last(), manifest, target)
    } finally {
        if (process.isAlive) process.destroyForcibly()
    }
}

/** One native stack per JVM. Never let classifier discovery or system search select it. */
internal object NativeRuntime {
    private var selected: Path? = null
    private var failure: Throwable? = null
    private val loaded = ArrayList<Path>()

    @Synchronized
    fun selectedRoot(): Path? = selected

    @Synchronized
    fun loadedPaths(): List<Path> = loaded.toList()

    @Synchronized
    fun load(installation: NativeInstallation) {
        val root = installation.root.toRealPath()
        selected?.let {
            failure?.let { throw IllegalStateException("Native load previously failed; restart the JVM before retrying.", it) }
            require(it == root) { "A different native bundle is already active; restart the JVM to change versions." }
            return
        }
        require(System.getenv().keys.none { it == "LD_PRELOAD" || it == "LD_LIBRARY_PATH" || it.startsWith("DYLD_") }) {
            "Remove LD_PRELOAD/LD_LIBRARY_PATH/DYLD_* before local inference; these can bypass the selected bundle."
        }
        System.setProperty("org.bytedeco.javacpp.loadlibraries", "false")
        System.setProperty("org.bytedeco.javacpp.loadLibraries", "false")
        // Disable generated static Loader.load() calls before loading JNI or constructing callbacks.
        // Absolute System.load has no loadLibrary fallback on failure.
        selected = root
        try {
            installation.manifest.loadOrder.forEach { relative ->
                val file = root.resolve(safeNativePath(relative))
                System.load(file.toString())
                loaded.add(file)
            }
            // System.load reports every failure mode as a Throwable, linkage errors included.
        } catch (
            @Suppress("TooGenericExceptionCaught") t: Throwable,
        ) {
            failure = t
            throw IllegalStateException("Loading selected native bundle at $root failed: ${t.message}. No system fallback.", t)
        }
    }
}
