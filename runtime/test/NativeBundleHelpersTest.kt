package org.gsio.kkt.runtime

import java.io.InputStream
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.attribute.PosixFilePermissions
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class NativeBundleHelpersTest {
    private val noProbe: (Path, NativeManifest, NativePlatform) -> Unit = { _, _, _ -> }

    private val cudaManifest =
        NativeFixtures.manifest(
            platform = NativePlatform.Cuda,
            files = NativeFixtures.metalFiles.mapKeys { it.key.replace(".dylib", ".so").replace("metal", "cuda") },
        )

    /** A stand-in GPU probe: [body] is shell that prints what the real probe would print. */
    private fun probeRoot(body: String): Path {
        val root = createTempDirectory("kinfer-probe")
        val script = root.resolve("bin/k-infer-probe")
        Files.createDirectories(script.parent)
        Files.write(script, "#!/bin/sh\n$body\n".toByteArray())
        Files.setPosixFilePermissions(script, PosixFilePermissions.fromString("rwx------"))
        return root
    }

    @Test
    fun canonicalResolvesSymlinksOnlyInTheExistingPrefix() {
        val real = createTempDirectory("kinfer-real")
        val link = createTempDirectory("kinfer-link").resolve("alias")
        Files.createSymbolicLink(link, real)
        assertEquals(real.toRealPath(), canonical(link))
        assertEquals(
            real.toRealPath().resolve("lib/libtritonserver.dylib"),
            canonical(link.resolve("lib/libtritonserver.dylib")),
        )
        assertEquals(Path.of("/").toRealPath(), canonical(Path.of("/")))
        assertTrue(canonical(Path.of("relative-child")).isAbsolute)
    }

    @Test
    fun digestHelpersAgreeAcrossBuffersAndRejectUnsafePaths() {
        val dir = createTempDirectory("kinfer-digest")
        assertEquals("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", sha256("abc".toByteArray()))
        val small = Files.write(dir.resolve("small"), "abc".toByteArray())
        assertEquals(sha256("abc".toByteArray()), fileSha256(small))
        // Larger than the streaming buffer, so the incremental digest has to match the one-shot one.
        val payload = ByteArray(200_000) { (it % 251).toByte() }
        val large = Files.write(dir.resolve("large"), payload)
        assertEquals(sha256(payload), fileSha256(large))

        assertEquals(Path.of("lib/libtritonserver.dylib"), safeNativePath("lib/libtritonserver.dylib"))
        for (unsafe in listOf("", "   ", "a".repeat(241), "lib/\u0000evil", "/abs", "a/../b", "a//b", "C:x", "a\\b")) {
            assertFailsWith<IllegalArgumentException>("accepted unsafe path '$unsafe'") { safeNativePath(unsafe) }
        }
    }

    @Test
    fun versionComparisonPadsMissingComponentsAndRejectsGarbage() {
        assertTrue(versionAtLeast("14", "14.0"))
        assertTrue(versionAtLeast("14.0.1", "14"))
        assertFalse(versionAtLeast("13.9.9", "14"))
        assertFalse(versionAtLeast("abc", "2.39"))
        assertTrue(versionAtLeast("2.39", "abc"))
    }

    @Test
    fun metalProbeChecksTheOsBaselineAndTheDeviceLine() {
        val manifest = NativeFixtures.manifest()
        runNativeProbe(probeRoot("echo \"metal 1\""), manifest.copy(minimumOs = "1.0"), NativePlatform.Metal)

        val tooOld =
            assertFailsWith<IllegalArgumentException> {
                runNativeProbe(probeRoot("echo \"metal 1\""), manifest.copy(minimumOs = "99.0"), NativePlatform.Metal)
            }
        assertTrue(tooOld.message!!.contains("requires macOS >= 99.0"), tooOld.message)

        val noDevice =
            assertFailsWith<IllegalArgumentException> {
                runNativeProbe(probeRoot("echo \"metal 0\""), manifest.copy(minimumOs = "1.0"), NativePlatform.Metal)
            }
        assertTrue(noDevice.message!!.contains("Metal device is unavailable"), noDevice.message)

        val failed =
            assertFailsWith<IllegalArgumentException> {
                runNativeProbe(
                    probeRoot("echo \"probe crashed\"\nexit 3"),
                    manifest.copy(minimumOs = "1.0"),
                    NativePlatform.Metal,
                )
            }
        assertTrue(failed.message!!.contains("Native GPU/ABI probe failed"), failed.message)
        assertTrue(failed.message!!.contains("probe crashed"), failed.message)
    }

    @Test
    fun cudaProbeChecksGlibcAndDriverLines() {
        val good = "echo \"glibc 2.39\"\necho \"cuda 13000 121\""
        runNativeProbe(probeRoot(good), cudaManifest.copy(minimumOs = "1.0"), NativePlatform.Cuda)

        val glibc =
            assertFailsWith<IllegalArgumentException> {
                runNativeProbe(probeRoot(good), cudaManifest.copy(minimumOs = "99.0"), NativePlatform.Cuda)
            }
        assertTrue(glibc.message!!.contains("requires glibc >= 99.0"), glibc.message)

        val driver =
            assertFailsWith<IllegalArgumentException> {
                runNativeProbe(
                    probeRoot("echo \"glibc 2.39\"\necho \"cuda 12000 121\""),
                    cudaManifest.copy(minimumOs = "1.0"),
                    NativePlatform.Cuda,
                )
            }
        assertTrue(driver.message!!.contains("CUDA requires a compatible driver"), driver.message)
    }

    @Test
    fun oversizedManifestsAndProbesAreRejectedBeforeAnyExtraction() {
        val resources = NativeFixtures.resources()
        val cache = BundleCache(createTempDirectory("kinfer-cache"), resources)

        val oversizedManifest =
            assertFailsWith<IllegalArgumentException> {
                cache.provision(ByteArray(1024 * 1024 + 1) { ' '.code.toByte() }, NativePlatform.Metal)
            }
        assertTrue(oversizedManifest.message!!.contains("manifest exceeds size limit"), oversizedManifest.message)

        val base = NativeFixtures.manifest()
        val hugeProbe =
            base.copy(
                files = base.files.map { if (it.path == base.probe) it.copy(size = 64L * 1024 * 1024 + 1) else it },
            )
        val oversizedProbe =
            assertFailsWith<IllegalArgumentException> {
                cache.withProbe(NativeFixtures.bytes(hugeProbe), NativePlatform.Metal) { _, _ -> }
            }
        assertTrue(oversizedProbe.message!!.contains("probe exceeds size limit"), oversizedProbe.message)
        assertTrue(resources.opened.isEmpty(), "nothing is read from the bundle before the limits are checked")
    }

    @Test
    fun cachePathsThatAreNotPrivateDirectoriesAreRejected() {
        val cache = createTempDirectory("kinfer-cache")
        Files.write(cache.resolve(NativePlatform.Metal.id), byteArrayOf(1))
        val resources = NativeFixtures.resources()
        val error =
            assertFailsWith<IllegalArgumentException> {
                BundleCache(cache, resources).provision(resources.manifest, NativePlatform.Metal)
            }
        assertTrue(error.message!!.contains("Unsafe native cache directory"), error.message)
    }

    @Test
    fun verificationCoversPermissionsContentAndStrayFiles() {
        val runtime = NativeFixtures.writeRuntime(createTempDirectory("kinfer-runtime"))
        val manifest = NativeFixtures.manifest()
        val cache = BundleCache(createTempDirectory("kinfer-cache"), NativeFixtures.resources())
        cache.verify(runtime, manifest)

        val probe = runtime.resolve("bin/k-infer-probe")
        Files.setPosixFilePermissions(probe, PosixFilePermissions.fromString("rw-------"))
        val notExecutable = assertFailsWith<IllegalArgumentException> { cache.verify(runtime, manifest) }
        assertTrue(notExecutable.message!!.contains("probe is not executable"), notExecutable.message)
        Files.setPosixFilePermissions(probe, PosixFilePermissions.fromString("rwx------"))

        Files.write(runtime.resolve("lib/extra.dylib"), byteArrayOf(1))
        val stray = assertFailsWith<IllegalArgumentException> { cache.verify(runtime, manifest) }
        assertTrue(stray.message!!.contains("Unexpected native bundle file"), stray.message)
        Files.delete(runtime.resolve("lib/extra.dylib"))

        Files.delete(runtime.resolve("lib/libtritonserver.dylib"))
        val missing = assertFailsWith<IllegalArgumentException> { cache.verify(runtime, manifest) }
        assertTrue(missing.message!!.contains("integrity failure"), missing.message)

        val absent = assertFailsWith<IllegalArgumentException> { cache.verify(runtime.resolve("nope"), manifest) }
        assertTrue(absent.message!!.contains("missing or a symlink"), absent.message)
    }

    @Test
    fun provisioningFallsBackToThePlatformDefaultCacheLocation() {
        val empty =
            object : NativeResources {
                override fun open(path: String): InputStream? = null
            }
        val metal =
            assertFailsWith<IllegalStateException> {
                NativeProvisioner(
                    env = emptyMap(),
                    platform = { NativePlatform.Metal },
                    resources = empty,
                    cacheRoot = null,
                    probe = noProbe,
                ).provision(null)
            }
        assertTrue(metal.message!!.contains("No bundled native distribution for macos-arm64-metal"), metal.message)

        val cuda =
            assertFailsWith<IllegalStateException> {
                NativeProvisioner(
                    env = mapOf("XDG_CACHE_HOME" to "/tmp/k-infer-xdg-cache"),
                    platform = { NativePlatform.Cuda },
                    resources = empty,
                    cacheRoot = null,
                    probe = noProbe,
                ).provision(null)
            }
        assertTrue(cuda.message!!.contains("linux-arm64-cuda-sm121"), cuda.message)
    }

    @Test
    fun sharedSelectionNeverAdoptsAnUnrelatedBackendDirectory() {
        val error = runCatching { NativeProvisioner.forBackends(Path.of("/nonexistent/k-infer/backends")) }.exceptionOrNull()
        assertNotNull(error, "an unrelated backend directory must never be accepted")
    }

    @Test
    fun aBundleThatCannotBeLoadedPoisonsTheJvmSelection() {
        // The loader refuses to run at all with library-injection variables present.
        if (System.getenv().keys.any { it == "LD_PRELOAD" || it == "LD_LIBRARY_PATH" || it.startsWith("DYLD_") }) return
        val root = NativeFixtures.writeRuntime(createTempDirectory("kinfer-load"))
        val manifest = NativeFixtures.manifest()
        val installation = NativeInstallation(root, root.resolve("backends"), manifest)

        val first = assertFailsWith<IllegalStateException> { NativeRuntime.load(installation) }
        assertTrue(first.message!!.contains("No system fallback"), first.message)
        assertEquals(root.toRealPath(), NativeRuntime.selectedRoot())
        assertContentEquals(emptyList(), NativeRuntime.loadedPaths())

        val again = assertFailsWith<IllegalStateException> { NativeRuntime.load(installation) }
        assertTrue(again.message!!.contains("previously failed"), again.message)
    }
}
