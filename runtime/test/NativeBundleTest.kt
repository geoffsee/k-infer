package org.gsio.kkt.runtime

import kotlinx.serialization.encodeToString
import java.io.ByteArrayInputStream
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.attribute.PosixFilePermissions
import java.util.concurrent.Callable
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

internal object NativeFixtures {
    val metalFiles =
        linkedMapOf(
            "lib/libjnijavacpp.dylib" to "javacpp".toByteArray(),
            "lib/libtritonserver.dylib" to "triton".toByteArray(),
            "lib/libjnitritonserver.dylib" to "jni".toByteArray(),
            "backends/metal/libtriton_metal.so" to "backend".toByteArray(),
            "bin/k-infer-probe" to "probe".toByteArray(),
            "licenses/triton-LICENSE" to "bsd".toByteArray(),
        )

    fun manifest(
        files: Map<String, ByteArray> = metalFiles,
        version: String = "0.1.0",
        platform: NativePlatform = NativePlatform.Metal,
    ) = NativeManifest(
        schema = 1,
        version = version,
        platform = platform.id,
        minimumOs = "14.0",
        minimumDriver = if (platform == NativePlatform.Cuda) 13000 else 0,
        gpu = if (platform == NativePlatform.Metal) "metal" else "sm_121",
        tritonVersion = NATIVE_TRITON_VERSION,
        javacppVersion = NATIVE_JAVACPP_VERSION,
        files = files.map { (p, b) -> NativeFile(p, sha256(b), b.size.toLong(), executable = p == "bin/k-infer-probe") },
        components = listOf(NativeComponent("triton-core", "2.71.0", "test", listOf("licenses/triton-LICENSE"))),
        loadOrder = files.keys.filter { it.startsWith("lib/") },
    )

    fun bytes(m: NativeManifest) = nativeJson.encodeToString(m).toByteArray()

    class MapResources(
        private val target: NativePlatform,
        val files: MutableMap<String, ByteArray>,
        var manifest: ByteArray,
    ) : NativeResources {
        val opened = CopyOnWriteArrayList<String>()

        override fun open(path: String): InputStream? {
            opened.add(path)
            val prefix = "native/${target.id}/"
            if (!path.startsWith(prefix)) return null
            val rel = path.removePrefix(prefix)
            return (if (rel == "manifest.json") manifest else files[rel])?.let(::ByteArrayInputStream)
        }
    }

    fun resources(files: Map<String, ByteArray> = metalFiles): MapResources =
        MapResources(NativePlatform.Metal, files.toMutableMap(), bytes(manifest(files)))

    fun writeRuntime(
        dir: Path,
        files: Map<String, ByteArray> = metalFiles,
    ): Path {
        files.forEach { (p, b) ->
            val f = dir.resolve(p)
            Files.createDirectories(f.parent)
            Files.write(f, b)
            if (p == "bin/k-infer-probe") Files.setPosixFilePermissions(f, PosixFilePermissions.fromString("rwx------"))
        }
        Files.write(dir.resolve("manifest.json"), bytes(manifest(files)))
        return dir
    }
}

/** Separate-JVM participant for the inter-process provisioning test. */
object NativeCacheChild {
    @JvmStatic
    fun main(args: Array<String>) {
        val res = NativeFixtures.resources()
        val (dir, _) = BundleCache(Path.of(args[0]), res).provision(res.manifest, NativePlatform.Metal)
        println("DIR=$dir")
    }
}

class NativeBundleTest {
    private val noProbe: (Path, NativeManifest, NativePlatform) -> Unit = { _, _, _ -> }

    private fun provisioner(
        cache: Path,
        env: Map<String, String> = emptyMap(),
        res: NativeResources = NativeFixtures.resources(),
        probe: (Path, NativeManifest, NativePlatform) -> Unit = noProbe,
        platform: NativePlatform = NativePlatform.Metal,
    ) = NativeProvisioner(env = env, platform = { platform }, resources = res, cacheRoot = cache, probe = probe)

    @Test
    fun detectsSupportedPlatformsAndRejectsOthers() {
        assertEquals(NativePlatform.Metal, NativePlatform.detect("Mac OS X", "aarch64"))
        assertEquals(NativePlatform.Cuda, NativePlatform.detect("Linux", "aarch64"))
        assertFailsWith<IllegalArgumentException> { NativePlatform.detect("Linux", "amd64") }
        assertFailsWith<IllegalArgumentException> { NativePlatform.detect("Mac OS X", "x86_64") }
        assertFailsWith<IllegalStateException> { NativePlatform.detect("Windows 11", "aarch64") }
    }

    @Test
    fun gpuCompatibilityRequiresDriverAndSm121() {
        val cuda =
            NativeFixtures.manifest(
                platform = NativePlatform.Cuda,
                files =
                    NativeFixtures.metalFiles.mapKeys {
                        it.key.replace(".dylib", ".so").replace("metal", "cuda")
                    },
            )
        validateGpu("cuda 13000 121", cuda, NativePlatform.Cuda)
        assertFailsWith<IllegalArgumentException> { validateGpu("cuda 12080 121", cuda, NativePlatform.Cuda) }
        assertFailsWith<IllegalArgumentException> { validateGpu("cuda 13000 90", cuda, NativePlatform.Cuda) }
        assertFailsWith<IllegalArgumentException> { validateGpu("garbage", cuda, NativePlatform.Cuda) }
        validateGpu("metal 1", NativeFixtures.manifest(), NativePlatform.Metal)
        assertFailsWith<IllegalArgumentException> { validateGpu("metal 0", NativeFixtures.manifest(), NativePlatform.Metal) }
        assertTrue(versionAtLeast("2.39", "2.39"))
        assertTrue(versionAtLeast("15.1", "14.0"))
        assertFalse(versionAtLeast("2.35", "2.39"))
    }

    @Test
    fun manifestValidationRejectsUnsafeOrIncompleteBundles() {
        NativeFixtures.manifest().validate(NativePlatform.Metal)
        for (bad in listOf("../escape", "/abs", "a/./b", "a//b", "a\\b", "C:x", "a/../b")) {
            assertFailsWith<IllegalArgumentException>(bad) { safeNativePath(bad) }
        }
        val m = NativeFixtures.manifest()
        assertFailsWith<IllegalArgumentException> { m.validate(NativePlatform.Cuda) }
        assertFailsWith<IllegalArgumentException> { m.copy(tritonVersion = "2.70.0").validate(NativePlatform.Metal) }
        assertFailsWith<IllegalArgumentException> {
            m.copy(components = m.components.map { it.copy(licenses = emptyList()) }).validate(NativePlatform.Metal)
        }
        assertFailsWith<IllegalArgumentException> { m.copy(loadOrder = m.loadOrder.drop(1)).validate(NativePlatform.Metal) }
        assertFailsWith<IllegalArgumentException> { m.copy(files = m.files + m.files.first()).validate(NativePlatform.Metal) }
        assertFailsWith<IllegalArgumentException> {
            m
                .copy(
                    files = m.files.map { it.copy(path = "../" + it.path) },
                ).validate(NativePlatform.Metal)
        }
        assertFailsWith<IllegalArgumentException> {
            m.copy(files = m.files.map { it.copy(size = MAX_NATIVE_BYTES + 1) }).validate(NativePlatform.Metal)
        }
    }

    @Test
    fun extractsVerifiesAndReusesCache() {
        val cache = createTempDirectory("kinfer-cache")
        val res = NativeFixtures.resources()
        val first = provisioner(cache, res = res).provision(null)
        assertTrue(Files.isRegularFile(first.root.resolve("lib/libtritonserver.dylib")))
        assertEquals(first.root.resolve("backends"), first.backends)
        assertTrue(first.root.startsWith(cache.toRealPath().resolve(NativePlatform.Metal.id)))
        val opens = res.opened.size
        val second = provisioner(cache, res = res).provision(null)
        assertEquals(first.root, second.root)
        // Warm cache: only the manifest and probe are read again, not the full bundle.
        assertEquals(
            listOf("manifest.json", "bin/k-infer-probe"),
            res.opened.drop(opens).map {
                it.substringAfterLast("${NativePlatform.Metal.id}/")
            },
        )
        assertTrue(Files.list(cache.resolve(NativePlatform.Metal.id)).use { s -> s.noneMatch { it.fileName.toString().startsWith(".") } })
    }

    @Test
    fun corruptResourceFailsWithoutPromotion() {
        val cache = createTempDirectory("kinfer-cache")
        val res = NativeFixtures.resources()
        res.files["lib/libtritonserver.dylib"] = "tampered".toByteArray()
        val error = assertFailsWith<IllegalArgumentException> { provisioner(cache, res = res).provision(null) }
        assertTrue(error.message!!.contains("libtritonserver"), error.message)
        Files.list(cache.resolve(NativePlatform.Metal.id)).use { s ->
            assertTrue(s.noneMatch { Files.isDirectory(it) }, "no promoted or leftover staging directory")
        }
    }

    @Test
    fun missingResourceFailsWithoutSystemFallback() {
        val res = NativeFixtures.resources()
        res.files.remove("lib/libjnitritonserver.dylib")
        val error = assertFailsWith<IllegalStateException> { provisioner(createTempDirectory("c"), res = res).provision(null) }
        assertTrue(error.message!!.contains("no system fallback"), error.message)
    }

    @Test
    fun corruptedActiveCacheIsReportedNotOverwritten() {
        val cache = createTempDirectory("kinfer-cache")
        val first = provisioner(cache).provision(null)
        val lib = first.root.resolve("lib/libtritonserver.dylib")
        Files.write(lib, "changed".toByteArray())
        assertFailsWith<IllegalArgumentException> { provisioner(cache).provision(null) }
        assertEquals("changed", Files.readString(lib), "active version is never overwritten")
        Files.write(lib, "triton".toByteArray())
        Files.write(first.root.resolve("lib/extra.dylib"), byteArrayOf(1))
        assertFailsWith<IllegalArgumentException> { provisioner(cache).provision(null) }
    }

    @Test
    fun interruptedStagingIsIgnoredAndUnrelatedContentsKept() {
        val cache = createTempDirectory("kinfer-cache")
        val platformDir = Files.createDirectories(cache.resolve(NativePlatform.Metal.id))
        val stale = Files.createDirectories(platformDir.resolve(".0.1.0-abc-staging-123/lib"))
        Files.write(stale.resolve("partial"), byteArrayOf(1))
        val unrelated = Files.write(cache.resolve("user-file.txt"), byteArrayOf(2))
        val other = Files.createDirectories(platformDir.resolve("0.0.9-oldhash"))
        provisioner(cache).provision(null)
        assertTrue(Files.exists(stale.resolve("partial")))
        assertTrue(Files.exists(unrelated))
        assertTrue(Files.isDirectory(other))
    }

    @Test
    fun symlinkedCacheEntriesAreRejected() {
        val cache = createTempDirectory("kinfer-cache")
        val first = provisioner(cache).provision(null)
        val lib = first.root.resolve("lib/libtritonserver.dylib")
        val outside = Files.write(createTempDirectory("outside").resolve("evil"), "triton".toByteArray())
        Files.delete(lib)
        Files.createSymbolicLink(lib, outside)
        assertFailsWith<IllegalArgumentException> { provisioner(cache).provision(null) }

        // A symlink planted in place of a promoted bundle is rejected, not followed.
        val planted = createTempDirectory("kinfer-cache")
        val real = provisioner(createTempDirectory("kinfer-other")).provision(null).root
        val key = first.root.fileName.toString()
        Files.createDirectories(planted.resolve(NativePlatform.Metal.id))
        Files.createSymbolicLink(planted.resolve(NativePlatform.Metal.id).resolve(key), real)
        assertFailsWith<IllegalArgumentException> { provisioner(planted).provision(null) }
    }

    @Test
    fun probeRunsBeforeFullExtraction() {
        val cache = createTempDirectory("kinfer-cache")
        val res = NativeFixtures.resources()
        val error =
            assertFailsWith<IllegalArgumentException> {
                provisioner(cache, res = res, probe = { _, _, _ -> throw IllegalArgumentException("No Metal device") }).provision(null)
            }
        assertEquals("No Metal device", error.message)
        assertTrue(res.opened.none { it.endsWith("libtritonserver.dylib") })
        Files.list(cache.resolve(NativePlatform.Metal.id)).use { s -> assertTrue(s.noneMatch { Files.isDirectory(it) }) }
    }

    @Test
    fun noEmbeddedBundleFailsClearly() {
        val empty =
            object : NativeResources {
                override fun open(path: String): InputStream? = null
            }
        val error = assertFailsWith<IllegalStateException> { provisioner(createTempDirectory("c"), res = empty).provision(null) }
        assertTrue(error.message!!.contains("No system Triton installation is searched"))
    }

    @Test
    fun explicitOverridesTakePrecedenceAndFailClosed() {
        val runtime = NativeFixtures.writeRuntime(createTempDirectory("kinfer-runtime"))
        val cache = createTempDirectory("kinfer-cache")
        val res = NativeFixtures.resources()
        val probed = CopyOnWriteArrayList<Path>()
        val selected =
            provisioner(
                cache,
                env = mapOf("TRITON_RUNTIME_DIR" to runtime.toString()),
                res = res,
                probe = { dir, _, _ -> probed.add(dir) },
            ).provision(null)
        assertEquals(runtime.toRealPath(), selected.root)
        assertEquals(listOf(selected.root), probed)
        assertTrue(res.opened.isEmpty(), "embedded bundle is not consulted when an explicit runtime is set")

        val backends = Files.createDirectories(createTempDirectory("kinfer-dev").resolve("backends/metal"))
        Files.write(backends.resolve("libtriton_metal.so"), byteArrayOf(1))
        val dev =
            provisioner(cache, env = mapOf("TRITON_RUNTIME_DIR" to runtime.toString()), res = res)
                .provision(backends.parent.toString())
        assertEquals(backends.parent.toRealPath(), dev.backends)
        val home =
            provisioner(
                cache,
                env =
                    mapOf(
                        "TRITON_RUNTIME_DIR" to runtime.toString(),
                        "TRITON_HOME" to backends.parent.parent.toString(),
                    ),
                res = res,
            ).provision(null)
        assertEquals(backends.parent.toRealPath(), home.backends)

        // Invalid explicit overrides never fall through to the embedded bundle.
        for (env in listOf(
            mapOf("TRITON_RUNTIME_DIR" to createTempDirectory("empty").toString()),
            mapOf("TRITON_HOME" to "/nonexistent/k-infer"),
            mapOf("TRITON_RUNTIME_DIR" to ""),
        )) {
            assertFailsWith<IllegalArgumentException>(env.toString()) { provisioner(cache, env = env, res = res).provision(null) }
        }
        assertFailsWith<IllegalArgumentException> { provisioner(cache, res = res).provision("/some/backends") }
        assertFailsWith<IllegalArgumentException> {
            provisioner(cache, env = mapOf("TRITON_RUNTIME_DIR" to runtime.toString()), res = res).provision("/nonexistent/backends")
        }
        assertTrue(res.opened.isEmpty())

        Files.write(runtime.resolve("lib/libtritonserver.dylib"), "bad".toByteArray())
        assertFailsWith<IllegalArgumentException> {
            provisioner(cache, env = mapOf("TRITON_RUNTIME_DIR" to runtime.toString()), res = res).provision(null)
        }
    }

    @Test
    fun wrongPlatformBundleIsRejected() {
        val res = NativeFixtures.resources()
        val cudaRes = NativeFixtures.MapResources(NativePlatform.Cuda, res.files, res.manifest)
        assertFailsWith<IllegalArgumentException> {
            provisioner(createTempDirectory("c"), res = cudaRes, platform = NativePlatform.Cuda).provision(null)
        }
    }

    @Test
    fun concurrentProvisioningInOneProcessPromotesOnce() {
        val cache = createTempDirectory("kinfer-cache")
        val res = NativeFixtures.resources()
        val pool = Executors.newFixedThreadPool(8)
        try {
            val roots = pool.invokeAll((1..16).map { Callable { provisioner(cache, res = res).provision(null).root } }).map { it.get() }
            assertEquals(1, roots.toSet().size)
            assertEquals(1, res.opened.count { it.endsWith("lib/libtritonserver.dylib") })
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun concurrentProvisioningAcrossProcessesPromotesOnce() {
        val cache = createTempDirectory("kinfer-cache")
        val java = Path.of(System.getProperty("java.home"), "bin", "java").toString()
        val processes =
            (1..4).map {
                ProcessBuilder(java, "-cp", System.getProperty("java.class.path"), NativeCacheChild::class.java.name, cache.toString())
                    .redirectErrorStream(true)
                    .start()
            }
        val outputs =
            processes.map { p ->
                assertTrue(p.waitFor(60, TimeUnit.SECONDS))
                val out = p.inputStream.readAllBytes().decodeToString()
                assertEquals(0, p.exitValue(), out)
                out.lines().first { it.startsWith("DIR=") }
            }
        assertEquals(1, outputs.toSet().size)
        Files.list(cache.resolve(NativePlatform.Metal.id)).use { s ->
            assertEquals(1, s.filter { Files.isDirectory(it) }.count())
        }
    }

    @Test
    fun newBundleVersionGetsSeparateCacheEntry() {
        val cache = createTempDirectory("kinfer-cache")
        val a = provisioner(cache).provision(null)
        val files = NativeFixtures.metalFiles
        val res =
            NativeFixtures.MapResources(
                NativePlatform.Metal,
                files.toMutableMap(),
                NativeFixtures.bytes(NativeFixtures.manifest(files, version = "0.2.0")),
            )
        val b = provisioner(cache, res = res).provision(null)
        assertTrue(a.root != b.root && Files.isDirectory(a.root) && Files.isDirectory(b.root))
    }

    @Test
    fun unsupportedHostIsReportedBeforeAnyResourceAccess() {
        val res = NativeFixtures.resources()
        val p =
            NativeProvisioner(
                env = emptyMap(),
                platform = { NativePlatform.detect("Windows 11", "amd64") },
                resources = res,
                cacheRoot = createTempDirectory("c"),
                probe = noProbe,
            )
        assertFailsWith<IllegalArgumentException> { p.provision(null) }
        assertTrue(res.opened.isEmpty())
    }
}
