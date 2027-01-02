package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.apache.commons.compress.archivers.zip.ZipArchiveEntry
import org.apache.commons.compress.archivers.zip.ZipArchiveOutputStream
import java.nio.file.Files
import java.nio.file.NoSuchFileException
import java.nio.file.Path
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class NativeBundleTest {
    private val fixture = NativeFixture()
    private val root = fixture.root

    @AfterTest
    fun cleanup() = fixture.cleanup()

    private fun assertFails(
        expected: String,
        block: () -> Unit,
    ) {
        val error = assertFailsWith<NativeBundleException> { block() }
        assertTrue(expected in error.message.orEmpty(), "expected '$expected' in '${error.message}'")
    }

    private fun hostWith(info: BinaryInfo) = NativeHost(run = { "" }, inspect = { _, _ -> info })

    @Test
    fun safePaths() {
        for (value in listOf("../x", "/x", "a//b", "a/./b", "a\\b", "a:b", "", "a\u0000b", null, "x".repeat(241))) {
            assertFails("Unsafe") { safePath(value) }
        }
        assertEquals(Path.of("lib/a.so"), safePath("lib/a.so"))
    }

    @Test
    fun relativeInputCannotEscapeThroughSymlink() {
        val outside = Files.createDirectories(root.resolve("outside"))
        val inputs = Files.createDirectories(root.resolve("inputs"))
        Files.createSymbolicLink(inputs.resolve("escape"), outside)
        assertFails("escapes") { inputPath(inputs, "escape/a") }
        assertEquals(inputs.resolve("inside/a"), inputPath(inputs, "inside/a"))
    }

    @Test
    fun explicitAbsoluteInputsMustExist() {
        assertFails("does not exist") { inputPath(root, root.resolve("missing").toString()) }
        assertEquals(fixture.lockPath, inputPath(root.resolve("elsewhere"), fixture.lockPath.toString()))
    }

    @Test
    fun pinnedHash() {
        val path = fixture.write("input", "data")
        verifyPinned(path, buildJsonObject { put("sha256", digest(path)) })
        assertFails("corrupt") { verifyPinned(path, buildJsonObject { put("sha256", "0".repeat(64)) }) }
        assertFails("Unpinned") { verifyPinned(path, JsonObject(emptyMap())) }
    }

    @Test
    fun sdkSymlinkRejected() {
        Files.createSymbolicLink(root.resolve("link"), fixture.lockPath)
        assertFails("symlinks") { treeHash(root) }
    }

    @Test
    fun narrowExternalAllowlist() {
        assertTrue(external("libcuda.so.1", LINUX_CUDA))
        assertTrue(external("libcudart.so.13", LINUX_CUDA))
        assertTrue(external("/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcudart.so.13", LINUX_CUDA))
        assertTrue(external("libstdc++.so.6", LINUX_CUDA))
        assertTrue(external("/lib/aarch64-linux-gnu/libstdc++.so.6", LINUX_CUDA))
        assertTrue(external("lib/libstdc++.so.6", LINUX_CUDA))
        assertTrue(external("libgcc_s.so.1", LINUX_CUDA))
        assertTrue(external("/lib/aarch64-linux-gnu/libgcc_s.so.1", LINUX_CUDA))
        assertTrue(external("libnuma.so.1", LINUX_CUDA))
        assertTrue(external("/lib/aarch64-linux-gnu/libnuma.so.1", LINUX_CUDA))
        assertFalse(external("libcublas.so.13", LINUX_CUDA))
        assertFalse(external("libgomp.so.1", LINUX_CUDA))
        assertFalse(external("/opt/homebrew/lib/libz.dylib", MACOS_METAL))
        assertTrue(external("/usr/lib/libSystem.B.dylib", MACOS_METAL))
        assertTrue(external("/System/Library/Frameworks/Metal.framework/Versions/A/Metal", MACOS_METAL))
        assertTrue(external("/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation", MACOS_METAL))
    }

    @Test
    fun hostProvidedArtifactMatchesAbsoluteLibstdcxxPath() {
        val absolute =
            buildJsonObject {
                put("path", "/lib/aarch64-linux-gnu/libstdc++.so.6")
                put("destination", "lib/libstdc++.so.6")
                put("sha256", "0".repeat(64))
            }
        assertTrue(hostProvidedArtifact(absolute, LINUX_CUDA))
        assertFalse(hostProvidedArtifact(absolute, MACOS_METAL))
        val libgcc =
            buildJsonObject {
                put("path", "/lib/aarch64-linux-gnu/libgcc_s.so.1")
                put("destination", "lib/libgcc_s.so.1")
                put("sha256", "0".repeat(64))
            }
        assertTrue(hostProvidedArtifact(libgcc, LINUX_CUDA))
        val bundled =
            buildJsonObject {
                put("path", "lib/libtritonserver.so")
                put("destination", "lib/libtritonserver.so")
                put("sha256", "0".repeat(64))
            }
        assertFalse(hostProvidedArtifact(bundled, LINUX_CUDA))
        val copiedCublas =
            buildJsonObject {
                put("path", "lib/libcublas.so.13")
                put("destination", "lib/libcublas.so.13")
                put("sha256", "0".repeat(64))
            }
        assertFalse(hostProvidedArtifact(copiedCublas, LINUX_CUDA))
    }

    @Test
    fun sdcppBackendRequiresAPinnedTree() {
        val withoutTree = buildJsonObject { put("gpu", "sm_121") }
        assertFalse(withoutTree.includesSdcpp())
        val declared = buildJsonObject { put("sdcppRoot", "sdk/stable-diffusion") }
        assertTrue(declared.includesSdcpp())
        assertEquals("sdk/stable-diffusion", declared.sdcppRoot())
        // An empty string is not a declaration: the backend would have nothing to link.
        val blank = buildJsonObject { put("sdcppRoot", "") }
        assertFalse(blank.includesSdcpp())
    }

    @Test
    fun volatileSystemLicenseMatchesAbsoluteLinuxPathsOnly() {
        val systemDoc =
            buildJsonObject {
                put("path", "/usr/share/doc/libgcc-s1/copyright")
                put("destination", "licenses/libgcc-LICENSE")
                put("sha256", "0".repeat(64))
            }
        assertTrue(volatileSystemLicense(systemDoc, LINUX_CUDA))
        assertFalse(volatileSystemLicense(systemDoc, MACOS_METAL))
        val relativeCopy =
            buildJsonObject {
                put("path", "licenses/libgomp-NOTICE")
                put("destination", "licenses/libgomp-NOTICE")
                put("sha256", "0".repeat(64))
            }
        assertFalse(volatileSystemLicense(relativeCopy, LINUX_CUDA))
    }

    @Test
    fun closureTreatsAbsoluteLibstdcxxAsHostProvided() {
        val host =
            hostWith(
                BinaryInfo(
                    dependencies = listOf("/lib/aarch64-linux-gnu/libstdc++.so.6", "libc.so.6"),
                    baseline = "2.17",
                ),
            )
        host.closure(listOf(root.resolve("liba.so")), LINUX_CUDA, "2.39")
    }

    @Test
    fun closureFailsOnUnresolvedDependency() {
        val host = hostWith(BinaryInfo(dependencies = listOf("libmissing.so"), baseline = "2.17"))
        assertFails("Unresolved") { host.closure(listOf(root.resolve("liba.so")), LINUX_CUDA, "2.39") }
    }

    @Test
    fun closureFailsOnWrongAbi() {
        val host = hostWith(BinaryInfo(baseline = "2.40"))
        assertFails("ABI baseline exceeded") { host.closure(listOf(root.resolve("liba.so")), LINUX_CUDA, "2.39") }
    }

    @Test
    fun closureFailsOnAmbiguousSoname() {
        val host = hostWith(BinaryInfo(baseline = "2.17"))
        assertFails("Ambiguous") {
            host.closure(listOf(root.resolve("a/libx.so"), root.resolve("b/libx.so")), LINUX_CUDA, "2.39")
        }
    }

    @Test
    fun elfRelocationReplacesAbsoluteDependencies() {
        val calls = mutableListOf<List<String>>()
        val host =
            NativeHost(run = {
                calls += it
                ""
            })
        val path = root.resolve("backends/cuda/libtriton_cuda.so")
        host.relocate(
            path,
            LINUX_CUDA,
            BinaryInfo(listOf("/machine/libx.so", "libc.so.6")),
            mapOf("libx.so" to root.resolve("lib/libx.so")),
        )
        assertEquals(
            listOf(
                listOf("patchelf", "--replace-needed", "/machine/libx.so", "libx.so", path.toString()),
                listOf("patchelf", "--set-rpath", "\$ORIGIN:\$ORIGIN/../../lib", path.toString()),
            ),
            calls,
        )
    }

    @Test
    fun machORelocationUsesLoaderPathAndResigns() {
        val calls = mutableListOf<List<String>>()
        val host =
            NativeHost(run = {
                calls += it
                if (it[1] == "-l") "cmd LC_CODE_SIGNATURE" else ""
            })
        val path = root.resolve("lib/liba.dylib")
        val info =
            BinaryInfo(
                listOf("/opt/homebrew/lib/libb.dylib", "/usr/lib/libSystem.B.dylib"),
                listOf("/opt/x", "/opt/x"),
                listOf("/opt/liba.dylib"),
            )
        host.relocate(path, MACOS_METAL, info, mapOf("libb.dylib" to root.resolve("lib/libb.dylib")))
        val file = path.toString()
        assertEquals(
            listOf(
                listOf("otool", "-l", file),
                listOf("codesign", "--remove-signature", file),
                listOf("install_name_tool", "-change", "/opt/homebrew/lib/libb.dylib", "@loader_path/libb.dylib", file),
                listOf("install_name_tool", "-delete_rpath", "/opt/x", file),
                listOf("install_name_tool", "-id", "@rpath/liba.dylib", file),
                listOf("codesign", "--force", "--sign", "-", file),
                listOf("codesign", "--verify", "--strict", file),
            ),
            calls,
        )
    }

    @Test
    fun relocationValidationRejectsBuildMachineRpath() {
        val host = hostWith(BinaryInfo(rpaths = listOf("/machine/lib"), baseline = "2.17"))
        assertFails("rpath") { host.validateRelocated(listOf(root.resolve("liba.so")), LINUX_CUDA, "2.39") }
    }

    @Test
    fun relocationValidationRejectsAbsoluteMachODependenciesAndIds() {
        val dependency = hostWith(BinaryInfo(dependencies = listOf("/opt/libb.dylib"), baseline = "14.0"))
        val files = listOf(root.resolve("lib/liba.dylib"), root.resolve("lib/libb.dylib"))
        assertFails("Non-relocatable dependency") { dependency.validateRelocated(files, MACOS_METAL, "14.0") }
        val id = hostWith(BinaryInfo(ids = listOf("/opt/liba.dylib"), baseline = "14.0"))
        assertFails("install ID") { id.validateRelocated(files, MACOS_METAL, "14.0") }
        val good = hostWith(BinaryInfo(listOf("@loader_path/libb.dylib"), listOf("@loader_path/."), listOf("@rpath/x"), "14.0"))
        good.validateRelocated(files, MACOS_METAL, "14.0")
    }

    @Test
    fun jarSymlinkEntryRejected() {
        val jar = root.resolve("input.jar")
        ZipArchiveOutputStream(jar.toFile()).use { out ->
            val entry = ZipArchiveEntry("liba.so")
            entry.unixMode = 0xA1FF
            out.putArchiveEntry(entry)
            out.write("outside".toByteArray())
            out.closeArchiveEntry()
        }
        val spec =
            buildJsonObject {
                put("path", "input.jar")
                put("sha256", digest(jar))
                put("entry", "liba.so")
            }
        assertFails("symlink") { copyArtifact(spec, root, root.resolve("output.so")) }
    }

    @Test
    fun jarEntryIsExtracted() {
        val jar = root.resolve("input.jar")
        ZipArchiveOutputStream(jar.toFile()).use { out ->
            out.putArchiveEntry(ZipArchiveEntry("native/liba.so"))
            out.write("library".toByteArray())
            out.closeArchiveEntry()
        }
        val spec =
            buildJsonObject {
                put("path", "input.jar")
                put("sha256", digest(jar))
                put("entry", "native/liba.so")
            }
        copyArtifact(spec, root, root.resolve("out/liba.so"))
        assertEquals("library", Files.readString(root.resolve("out/liba.so")))
        assertFails("Missing jar entry") { copyArtifact(spec.with("entry" to JsonPrimitive("absent.so")), root, root.resolve("x")) }
    }

    @Test
    fun elfRpathMustReachDependency() {
        val a = root.resolve("backends/cuda/liba.so")
        val b = root.resolve("lib/libb.so")
        var rpath = "\$ORIGIN"
        val host =
            NativeHost(run = { "" }, inspect = { path, _ ->
                if (path ==
                    a
                ) {
                    BinaryInfo(listOf("libb.so"), listOf(rpath), baseline = "2.17")
                } else {
                    BinaryInfo(rpaths = listOf("\$ORIGIN"), baseline = "2.17")
                }
            })
        assertFails("cannot reach") { host.validateRelocated(listOf(a, b), LINUX_CUDA, "2.39") }
        rpath = "\$ORIGIN:\$ORIGIN/../../lib"
        host.validateRelocated(listOf(a, b), LINUX_CUDA, "2.39")
    }

    @Test
    fun verifyHashes() {
        val bundle = fixture.bundle()
        verifyBundle(bundle, MACOS_METAL, release = false)
        Files.writeString(bundle.resolve("lib/libtritonserver.dylib"), "tampered")
        assertFails("Corrupt") { verifyBundle(bundle, MACOS_METAL, release = false) }
    }

    @Test
    fun wrongPlatformOrUnapprovedRelease() {
        val bundle = fixture.bundle()
        assertFails("not approved") { verifyBundle(bundle, MACOS_METAL) }
        assertFails("wrong platform") { verifyBundle(bundle, LINUX_CUDA, release = false) }
    }

    @Test
    fun missingLicenseEvidence() {
        val bundle =
            fixture.bundle { manifest ->
                val component = (manifest.getValue("components") as JsonArray)[0] as JsonObject
                manifest["components"] = JsonArray(listOf(component.with("licenses" to JsonArray(emptyList()))))
            }
        assertFails("redistribution") { verifyBundle(bundle, MACOS_METAL, release = false) }
    }

    @Test
    fun unmanifestedContents() {
        val bundle = fixture.bundle()
        Files.writeString(bundle.resolve("unapproved.so"), "x")
        assertFails("Unmanifested") { verifyBundle(bundle, MACOS_METAL, release = false) }
    }

    @Test
    fun symlinkedContents() {
        val bundle = fixture.bundle()
        val path = bundle.resolve("lib/libtritonserver.dylib")
        Files.delete(path)
        Files.createSymbolicLink(path, fixture.lockPath)
        assertFails("symlink") { verifyBundle(bundle, MACOS_METAL, release = false) }
    }

    @Test
    fun incompleteManifest() {
        val bundle =
            fixture.bundle { manifest ->
                manifest["loadOrder"] = JsonArray((manifest.getValue("loadOrder") as JsonArray).take(1))
            }
        assertFails("Incomplete") { verifyBundle(bundle, MACOS_METAL, release = false) }
    }

    @Test
    fun unmanifestedSymlinkDirectory() {
        val bundle = fixture.bundle()
        Files.createSymbolicLink(bundle.resolve("empty-link"), root)
        assertFails("symlink") { verifyBundle(bundle, MACOS_METAL, release = false) }
    }

    @Test
    fun negativeFileSize() {
        val bundle =
            fixture.bundle { manifest ->
                val files = (manifest.getValue("files") as JsonArray).toMutableList()
                files[0] = (files[0] as JsonObject).with("size" to JsonPrimitive(-1))
                manifest["files"] = JsonArray(files)
            }
        assertFails("metadata") { verifyBundle(bundle, MACOS_METAL, release = false) }
    }

    @Test
    fun releaseGate() {
        fixture.bundle()
        assertFails("not approved") { assemble(fixture.lockPath, root.resolve("bundles"), root.resolve("out"), MACOS_METAL) }
        assemble(fixture.lockPath, root.resolve("bundles"), root.resolve("out"), MACOS_METAL, development = true)
        assertTrue(Files.isRegularFile(root.resolve("out/native/$MACOS_METAL/manifest.json")))
    }

    @Test
    fun universalRequiresBothAndKeepsPreviousOutput() {
        fixture.bundle(approved = true)
        val output = root.resolve("out")
        val sentinel = fixture.write("out/native/previous", "keep")
        assertFailsWith<NoSuchFileException> { assemble(fixture.lockPath, root.resolve("bundles"), output, "universal") }
        assertEquals("keep", Files.readString(sentinel))
        fixture.bundle(LINUX_CUDA, approved = true)
        assemble(fixture.lockPath, root.resolve("bundles"), output, "universal")
        assertFalse(Files.exists(sentinel))
        Files.list(output.resolve("native")).use { assertEquals(2, it.count()) }
        verifyBundle(output.resolve("native/$LINUX_CUDA"), LINUX_CUDA)
    }

    @Test
    fun mismatchedJvmJniVersions() {
        fixture.bundle(approved = true) { it["javacppVersion"] = JsonPrimitive("wrong") }
        assertFails("versions differ") { assemble(fixture.lockPath, root.resolve("bundles"), root.resolve("out"), MACOS_METAL) }
    }

    @Test
    fun noneAssemblyRemovesOnlyOwnedNativeOutput() {
        fixture.write("out/native/x")
        val unrelated = fixture.write("out/unrelated", "keep")
        assemble(fixture.lockPath, root.resolve("missing"), root.resolve("out"), "none")
        assertFalse(Files.exists(root.resolve("out/native")))
        assertTrue(Files.exists(unrelated))
    }

    @Test
    fun unknownModeAndMissingBundleRootFail() {
        assertFails("Unknown distribution mode") { assemble(fixture.lockPath, root, root.resolve("out"), "windows") }
        assertFails("--bundles") { assemble(fixture.lockPath, null, root.resolve("out"), MACOS_METAL) }
    }

    @Test
    fun invalidLocksAreRejected() {
        fixture.writeLock(lockJson().with("schema" to JsonPrimitive(2)))
        assertFails("Invalid native dependency lock") { readLock(fixture.lockPath) }
        fixture.writeLock(lockJson().with("bundleVersion" to JsonPrimitive("bad version")))
        assertFails("Invalid bundleVersion") { readLock(fixture.lockPath) }
    }
}
