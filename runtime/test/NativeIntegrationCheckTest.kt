package org.gsio.kkt.runtime

import java.nio.file.Path
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class NativeIntegrationCheckTest {
    private val bundleRoot = Path.of("/opt/k-infer/0.1.0")
    private val loaded =
        listOf(
            bundleRoot.resolve("lib/libjnijavacpp.dylib"),
            bundleRoot.resolve("lib/libtritonserver.dylib"),
        )

    @Test
    fun expectedLibrariesIncludeTheSelectedBackend() {
        val metal = expectedMappedLibraries(loaded, bundleRoot.resolve("backends"), NativePlatform.Metal)
        assertEquals(loaded + listOf(bundleRoot.resolve("backends/metal/libtriton_metal.so")), metal)
        val cuda = expectedMappedLibraries(loaded, bundleRoot.resolve("backends"), NativePlatform.Cuda)
        assertEquals(bundleRoot.resolve("backends/cuda/libtriton_cuda.so"), cuda.last())
    }

    @Test
    fun onlyTrailingAbsolutePathsOfInterestAreExtracted() {
        val snapshot =
            """
            Virtual Memory Map of process 1234
            __TEXT 1000-2000 [ 10.7M] r-x/r-x SM=COW  /opt/k-infer/0.1.0/lib/libtritonserver.dylib
            __DATA 2000-3000 [  1.0M] rw-/rw- SM=PRV  /usr/lib/libSystem.B.dylib
            mapped file without a leading slash lib/libtritonserver.dylib
            """.trimIndent()
        val paths =
            mappedLibraryPaths(
                snapshot,
                setOf("libtritonserver.dylib"),
                NativePlatform.Metal,
                exists = { false },
            )
        assertEquals(setOf(bundleRoot.resolve("lib/libtritonserver.dylib")), paths)
    }

    @Test
    fun macOsFirmlinkedPathsAreRewrittenToTheirPrivateLocation() {
        val snapshot = "__TEXT 1000-2000 r-x/r-x SM=COW  /var/folders/x/bundle/lib/libtritonserver.dylib"
        val privatePath = Path.of("/private/var/folders/x/bundle/lib/libtritonserver.dylib")
        val names = setOf("libtritonserver.dylib")
        assertEquals(
            setOf(privatePath),
            mappedLibraryPaths(snapshot, names, NativePlatform.Metal, exists = { it == privatePath }),
        )
        // Without the firmlinked twin the reported path is kept as-is.
        assertEquals(
            setOf(Path.of("/var/folders/x/bundle/lib/libtritonserver.dylib")),
            mappedLibraryPaths(snapshot, names, NativePlatform.Metal, exists = { false }),
        )
        // Linux has no firmlinks, so /private is never substituted there.
        assertEquals(
            setOf(Path.of("/var/folders/x/bundle/lib/libtritonserver.dylib")),
            mappedLibraryPaths(snapshot, names, NativePlatform.Cuda, exists = { true }),
        )
    }

    @Test
    fun verificationRequiresEveryExpectedLibraryAndNothingOutsideTheBundle() {
        val backend = bundleRoot.resolve("backends/metal/libtriton_metal.so")
        val expected = loaded + listOf(backend)
        verifyMappedLibraries(bundleRoot, expected, expected.toSet())

        val missingBackend =
            assertFailsWith<IllegalStateException> {
                verifyMappedLibraries(bundleRoot, expected, loaded.toSet())
            }
        assertTrue(missingBackend.message!!.contains("Mapped native libraries differ"), missingBackend.message)

        val foreign = Path.of("/usr/local/lib/libtritonserver.dylib")
        val outsideBundle =
            assertFailsWith<IllegalStateException> {
                verifyMappedLibraries(bundleRoot, expected, expected.toSet() + setOf(foreign))
            }
        assertTrue(outsideBundle.message!!.contains(foreign.toString()), outsideBundle.message)
    }

    @Test
    fun theProcessMapsSnapshotNamesLibrariesMappedIntoThisJvm() {
        val platform = runCatching { NativePlatform.detect() }.getOrNull() ?: return
        val snapshot = nativeProcessMapsSnapshot(platform)
        val names = setOf("libjvm.dylib", "libjvm.so")
        val mapped = mappedLibraryPaths(snapshot, names, platform)
        assertTrue(mapped.isNotEmpty(), "the running JVM's own library must appear in its process map")
        assertTrue(mapped.all { it.fileName.toString() in names }, "$mapped")
    }

    @Test
    fun missingModelRepositoryIsRejectedBeforeAnyNativeWork() {
        val absent = createTempDirectory("kinfer-check").resolve("absent-repository")
        val error = assertFailsWith<IllegalArgumentException> { NativeIntegrationCheck.main(arrayOf(absent.toString())) }
        assertTrue(error.message!!.contains("Model repository not found"), error.message)
    }
}
