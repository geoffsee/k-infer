package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.attribute.PosixFilePermissions
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

// Covers the whole assemble/pack pipeline; the size is the coverage.
@Suppress("LargeClass")
class NativePipelineTest {
    private val fixture = NativeFixture()
    private val root = fixture.root
    private val inputs = root.resolve("inputs")
    private val buildOutput = root.resolve("compile")
    private val calls = mutableListOf<List<String>>()

    @AfterTest
    fun cleanup() = fixture.cleanup()

    private val linuxInfos =
        mapOf(
            "libjnijavacpp.so" to BinaryInfo(listOf("libc.so.6"), listOf("\$ORIGIN"), baseline = "2.17"),
            "libtritonserver.so" to BinaryInfo(rpaths = listOf("\$ORIGIN"), baseline = "2.17"),
            "libjnitritonserver.so" to BinaryInfo(listOf("libtritonserver.so", "libjnijavacpp.so"), listOf("\$ORIGIN"), baseline = "2.17"),
            "libllama.so.1" to BinaryInfo(rpaths = listOf("\$ORIGIN"), baseline = "2.17"),
            "libtriton_libllama.so" to BinaryInfo(listOf("libllama.so.1"), listOf("\$ORIGIN/../../lib"), baseline = "2.17"),
            "libtriton_cuda.so" to BinaryInfo(listOf("libtritonserver.so"), listOf("\$ORIGIN:\$ORIGIN/../../lib"), baseline = "2.17"),
            "k-infer-probe" to BinaryInfo(listOf("libcuda.so.1"), listOf("\$ORIGIN:\$ORIGIN/../lib"), baseline = "2.17"),
        )
    private val host =
        NativeHost(run = {
            calls += it
            ""
        }, inspect = { path, _ -> linuxInfos.getValue(path.fileName.toString()) })

    private fun pinned(
        relative: String,
        destination: String,
    ): JsonObject {
        val path = fixture.write("inputs/$relative")
        return buildJsonObject {
            put("path", relative)
            put("sha256", digest(path))
            put("destination", destination)
        }
    }

    private fun linuxArtifacts(extraLibraries: List<String> = emptyList()): JsonArray {
        val license = pinned("LICENSE-triton", "licenses/triton-LICENSE")
        return JsonArray(
            (listOf("libjnijavacpp.so", "libtritonserver.so", "libjnitritonserver.so") + extraLibraries).map {
                pinned(it, "lib/$it").with(
                    "component" to JsonPrimitive(it),
                    "version" to JsonPrimitive("1"),
                    "provenance" to JsonPrimitive("test"),
                    "licenses" to JsonArray(listOf(license)),
                )
            },
        )
    }

    private fun preparePackage(
        lockSha256: String? = null,
        extraLibraries: List<String> = emptyList(),
    ) {
        fixture.writeLock(lockJson(linux = platformConfig("2.39", linuxArtifacts(extraLibraries))))
        fixture.write("repo/LICENSE", "Apache")
        fixture.write("compile/stage/backends/cuda/libtriton_cuda.so")
        fixture.write("compile/stage/bin/k-infer-probe")
        val evidence =
            buildJsonObject {
                put("platform", LINUX_CUDA)
                put("lockSha256", lockSha256 ?: digest(fixture.lockPath))
                put("sourceSha256", "abc")
            }
        Files.writeString(buildOutput.resolve("build-evidence.json"), formatJson(evidence))
    }

    @Test
    fun packageProducesAVerifiedRelocatedBundle() {
        preparePackage()
        val output = root.resolve("bundles")
        host.packageBundle(NativeJob(root.resolve("repo"), fixture.lockPath, inputs, output, LINUX_CUDA), buildOutput)
        val bundle = output.resolve(LINUX_CUDA)
        val manifest = verifyBundle(bundle, LINUX_CUDA, release = false)
        assertEquals(
            listOf("lib/libjnijavacpp.so", "lib/libtritonserver.so", "lib/libjnitritonserver.so"),
            manifest.getValue("loadOrder").jsonArray.map { it.jsonPrimitive.content },
        )
        assertEquals(4, manifest.getValue("components").jsonArray.size)
        val rpaths = calls.filter { it[1] == "--set-rpath" }.associate { Path.of(it[3]).fileName.toString() to it[2] }
        assertEquals("\$ORIGIN:\$ORIGIN/../../lib", rpaths["libtriton_cuda.so"])
        assertEquals("\$ORIGIN:\$ORIGIN/../lib", rpaths["k-infer-probe"])
        assertEquals("\$ORIGIN:\$ORIGIN/.", rpaths["libtritonserver.so"])
        assertEquals("rwx------", PosixFilePermissions.toString(Files.getPosixFilePermissions(bundle.resolve("bin/k-infer-probe"))))
        assertTrue(Files.readString(bundle.resolve("manifest.json")).startsWith("{\n  \"components\": ["))
        val again =
            assertFailsWith<NativeBundleException> {
                host.packageBundle(NativeJob(root.resolve("repo"), fixture.lockPath, inputs, output, LINUX_CUDA), buildOutput)
            }
        assertTrue("already exists" in again.message.orEmpty())
        Files.list(output).use { assertEquals(listOf(bundle), it.toList()) }
    }

    @Test
    fun packageSkipsStaleAbsoluteLibstdcxxWithoutPinCheck() {
        // Mirrors GX10 deploy locks that pinned /lib/aarch64-linux-gnu/libstdc++.so.6; an apt update
        // changes the live SHA-256. Host-provided entries must be ignored, not re-hashed.
        val license = pinned("LICENSE-triton", "licenses/triton-LICENSE")
        val staleLibstdcxx =
            buildJsonObject {
                put("path", "/lib/aarch64-linux-gnu/libstdc++.so.6")
                put("destination", "lib/libstdc++.so.6")
                put("sha256", "0".repeat(64))
                put("component", "libstdc++")
                put("version", "unknown")
                put("provenance", "local-file:/lib/aarch64-linux-gnu/libstdc++.so.6")
                put("licenses", JsonArray(listOf(license)))
            }
        val artifacts = JsonArray(linuxArtifacts().toList() + staleLibstdcxx)
        fixture.writeLock(lockJson(linux = platformConfig("2.39", artifacts)))
        fixture.write("repo/LICENSE", "Apache")
        fixture.write("compile/stage/backends/cuda/libtriton_cuda.so")
        fixture.write("compile/stage/bin/k-infer-probe")
        Files.writeString(
            buildOutput.resolve("build-evidence.json"),
            formatJson(
                buildJsonObject {
                    put("platform", LINUX_CUDA)
                    put("lockSha256", digest(fixture.lockPath))
                    put("sourceSha256", "abc")
                },
            ),
        )
        val bundling =
            NativeHost(run = {
                calls += it
                ""
            }, inspect = { path, _ ->
                val name = path.fileName.toString()
                if (name == "libtritonserver.so") {
                    BinaryInfo(
                        listOf("/lib/aarch64-linux-gnu/libstdc++.so.6", "libc.so.6"),
                        listOf("\$ORIGIN"),
                        baseline = "2.17",
                    )
                } else {
                    linuxInfos.getValue(name)
                }
            })
        val output = root.resolve("bundles-libstdcxx")
        bundling.packageBundle(NativeJob(root.resolve("repo"), fixture.lockPath, inputs, output, LINUX_CUDA), buildOutput)
        val bundle = output.resolve(LINUX_CUDA)
        val manifest = verifyBundle(bundle, LINUX_CUDA, release = false)
        val paths = manifest.arr("files").map { it.jsonObject.str("path") }
        assertTrue("lib/libstdc++.so.6" !in paths)
        assertTrue(calls.none { it.getOrNull(1) == "--replace-needed" && it.any { arg -> "libstdc++" in arg } })
    }

    @Test
    fun acquireSkipsHostProvidedLibstdcxxPin() {
        val bundled =
            buildJsonObject {
                put("path", "lib/libtritonserver.so")
                put("sha256", digest(fixture.write("inputs/lib/libtritonserver.so", "core")))
                put("destination", "lib/libtritonserver.so")
            }
        val staleLicense =
            buildJsonObject {
                put("path", "/usr/share/doc/libstdc++6/copyright")
                put("destination", "licenses/libstdcxx-LICENSE")
                put("sha256", "0".repeat(64))
            }
        val stale =
            buildJsonObject {
                put("path", "/lib/aarch64-linux-gnu/libstdc++.so.6")
                put("destination", "lib/libstdc++.so.6")
                put("sha256", "0".repeat(64))
                put("licenses", JsonArray(listOf(staleLicense)))
            }
        fixture.writeLock(lockJson(linux = platformConfig("2.39", JsonArray(listOf(bundled, stale)))))
        acquire(fixture.lockPath, inputs, LINUX_CUDA) { _, _ -> error("host libstdc++ must not be fetched") }
    }

    @Test
    fun acquireSkipsHostLibgccAndVolatileSystemLicensesOnBundledArtifacts() {
        val gomp = fixture.write("inputs/lib/libgomp.so.1", "gomp-bytes")
        val systemNotice = root.resolve("fake-doc/libgomp1/copyright")
        Files.createDirectories(systemNotice.parent)
        Files.writeString(systemNotice, "GCC RUNTIME LIBRARY EXCEPTION")
        val bundled =
            buildJsonObject {
                put("path", "lib/libgomp.so.1")
                put("sha256", digest(gomp))
                put("destination", "lib/libgomp.so.1")
                put(
                    "licenses",
                    JsonArray(
                        listOf(
                            buildJsonObject {
                                put("path", systemNotice.toString())
                                put("destination", "licenses/libgomp-LICENSE")
                                put("sha256", "0".repeat(64))
                            },
                        ),
                    ),
                )
            }
        val staleLibgcc =
            buildJsonObject {
                put("path", "/lib/aarch64-linux-gnu/libgcc_s.so.1")
                put("destination", "lib/libgcc_s.so.1")
                put("sha256", "0".repeat(64))
                put(
                    "licenses",
                    JsonArray(
                        listOf(
                            buildJsonObject {
                                put("path", "/usr/share/doc/libgcc-s1/copyright")
                                put("destination", "licenses/libgcc-LICENSE")
                                put("sha256", "0".repeat(64))
                            },
                        ),
                    ),
                )
            }
        val staleCudart =
            buildJsonObject {
                put("path", "/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcudart.so.13")
                put("destination", "lib/libcudart.so.13")
                put("sha256", "0".repeat(64))
            }
        val staleNuma =
            buildJsonObject {
                put("path", "/lib/aarch64-linux-gnu/libnuma.so.1")
                put("destination", "lib/libnuma.so.1")
                put("sha256", "0".repeat(64))
            }
        fixture.writeLock(
            lockJson(linux = platformConfig("2.39", JsonArray(listOf(bundled, staleLibgcc, staleCudart, staleNuma)))),
        )
        acquire(fixture.lockPath, inputs, LINUX_CUDA) { _, _ -> error("host or system license inputs must not be fetched") }
    }

    @Test
    fun packageCopiesVolatileSystemLicenseWithoutPinCheck() {
        val licenseBody = "system notice after apt update"
        val systemNotice = root.resolve("fake-doc/libcublas/copyright")
        Files.createDirectories(systemNotice.parent)
        Files.writeString(systemNotice, licenseBody)
        val cublasLicense =
            buildJsonObject {
                put("path", systemNotice.toString())
                put("destination", "licenses/libcublas-LICENSE")
                put("sha256", "0".repeat(64))
            }
        val artifacts =
            JsonArray(
                linuxArtifacts().map { artifact ->
                    (artifact as JsonObject).with("licenses" to JsonArray(listOf(cublasLicense)))
                },
            )
        fixture.writeLock(lockJson(linux = platformConfig("2.39", artifacts)))
        fixture.write("repo/LICENSE", "Apache")
        fixture.write("compile/stage/backends/cuda/libtriton_cuda.so")
        fixture.write("compile/stage/bin/k-infer-probe")
        Files.writeString(
            buildOutput.resolve("build-evidence.json"),
            formatJson(
                buildJsonObject {
                    put("platform", LINUX_CUDA)
                    put("lockSha256", digest(fixture.lockPath))
                    put("sourceSha256", "abc")
                },
            ),
        )
        val output = root.resolve("bundles-system-license")
        host.packageBundle(NativeJob(root.resolve("repo"), fixture.lockPath, inputs, output, LINUX_CUDA), buildOutput)
        val bundledNotice = output.resolve("$LINUX_CUDA/licenses/libcublas-LICENSE")
        assertEquals(licenseBody, Files.readString(bundledNotice))
        verifyBundle(output.resolve(LINUX_CUDA), LINUX_CUDA, release = false)
    }

    @Test
    fun packageSkipsStaleAbsoluteLibgccWithoutPinCheck() {
        val license = pinned("LICENSE-triton", "licenses/triton-LICENSE")
        val staleLibgcc =
            buildJsonObject {
                put("path", "/lib/aarch64-linux-gnu/libgcc_s.so.1")
                put("destination", "lib/libgcc_s.so.1")
                put("sha256", "0".repeat(64))
                put("component", "libgcc_s")
                put("version", "unknown")
                put("provenance", "local-file:/lib/aarch64-linux-gnu/libgcc_s.so.1")
                put("licenses", JsonArray(listOf(license)))
            }
        val artifacts = JsonArray(linuxArtifacts().toList() + staleLibgcc)
        fixture.writeLock(lockJson(linux = platformConfig("2.39", artifacts)))
        fixture.write("repo/LICENSE", "Apache")
        fixture.write("compile/stage/backends/cuda/libtriton_cuda.so")
        fixture.write("compile/stage/bin/k-infer-probe")
        Files.writeString(
            buildOutput.resolve("build-evidence.json"),
            formatJson(
                buildJsonObject {
                    put("platform", LINUX_CUDA)
                    put("lockSha256", digest(fixture.lockPath))
                    put("sourceSha256", "abc")
                },
            ),
        )
        val bundling =
            NativeHost(run = {
                calls += it
                ""
            }, inspect = { path, _ ->
                val name = path.fileName.toString()
                if (name == "libtritonserver.so") {
                    BinaryInfo(
                        listOf("/lib/aarch64-linux-gnu/libgcc_s.so.1", "libc.so.6"),
                        listOf("\$ORIGIN"),
                        baseline = "2.17",
                    )
                } else {
                    linuxInfos.getValue(name)
                }
            })
        val output = root.resolve("bundles-libgcc")
        bundling.packageBundle(NativeJob(root.resolve("repo"), fixture.lockPath, inputs, output, LINUX_CUDA), buildOutput)
        val paths = verifyBundle(output.resolve(LINUX_CUDA), LINUX_CUDA, release = false).arr("files").map { it.jsonObject.str("path") }
        assertTrue("lib/libgcc_s.so.1" !in paths)
        assertTrue(calls.none { it.getOrNull(1) == "--replace-needed" && it.any { arg -> "libgcc_s" in arg } })
    }

    @Test
    fun packagesLibllamaBackendWhenItsRuntimeIsPinned() {
        preparePackage(extraLibraries = listOf("libllama.so.1"))
        val plugin = "backends/libllama/libtriton_libllama.so"
        fixture.write("compile/stage/$plugin")
        val output = root.resolve("bundles")
        host.packageBundle(NativeJob(root.resolve("repo"), fixture.lockPath, inputs, output, LINUX_CUDA), buildOutput)
        val manifest = verifyBundle(output.resolve(LINUX_CUDA), LINUX_CUDA, release = false)
        val paths = manifest.arr("files").map { it.jsonObject.str("path") }
        assertTrue(plugin in paths && "lib/libllama.so.1" in paths)
    }

    @Test
    fun packageRejectsMismatchedEvidenceAndMissingRuntimeLibraries() {
        preparePackage(lockSha256 = "0".repeat(64))
        val mismatch =
            assertFailsWith<NativeBundleException> {
                host.packageBundle(NativeJob(root, fixture.lockPath, inputs, root.resolve("b"), LINUX_CUDA), buildOutput)
            }
        assertTrue("lock mismatch" in mismatch.message.orEmpty())
        fixture.writeLock(lockJson())
        Files.writeString(
            buildOutput.resolve("build-evidence.json"),
            formatJson(
                buildJsonObject {
                    put("platform", LINUX_CUDA)
                    put("lockSha256", digest(fixture.lockPath))
                },
            ),
        )
        val blocked =
            assertFailsWith<NativeBundleException> {
                host.packageBundle(NativeJob(root, fixture.lockPath, inputs, root.resolve("b"), LINUX_CUDA), buildOutput)
            }
        assertTrue("Packaging blocked" in blocked.message.orEmpty())
    }

    @Test
    fun packageRequiresRedistributionEvidence() {
        preparePackage()
        val artifacts = linuxArtifacts().map { (it as JsonObject).with("licenses" to JsonArray(emptyList())) }
        fixture.writeLock(lockJson(linux = platformConfig("2.39", JsonArray(artifacts))))
        Files.writeString(
            buildOutput.resolve("build-evidence.json"),
            formatJson(
                buildJsonObject {
                    put("platform", LINUX_CUDA)
                    put("lockSha256", digest(fixture.lockPath))
                },
            ),
        )
        val error =
            assertFailsWith<NativeBundleException> {
                host.packageBundle(NativeJob(root.resolve("repo"), fixture.lockPath, inputs, root.resolve("b"), LINUX_CUDA), buildOutput)
            }
        assertTrue("redistribution evidence" in error.message.orEmpty())
        Files.list(root.resolve("b")).use { assertEquals(0, it.count(), "a failed package leaves no staging directory") }
    }

    @Test
    fun buildRunsOnlyOnTheMatchingHostWithPinnedInputs() {
        val mac = HostPlatform("Mac OS X", "aarch64")
        val wrongHost =
            assertFailsWith<NativeBundleException> {
                host.nativeBuild(
                    NativeJob(root, fixture.lockPath, inputs, root.resolve("o"), LINUX_CUDA),
                    mac,
                )
            }
        assertTrue("matching Arm64 host" in wrongHost.message.orEmpty())
        val intel = HostPlatform("Mac OS X", "x86_64")
        assertFailsWith<NativeBundleException> {
            host.nativeBuild(NativeJob(root, fixture.lockPath, inputs, root.resolve("o"), MACOS_METAL), intel)
        }
        val blocked =
            assertFailsWith<NativeBundleException> {
                host.nativeBuild(
                    NativeJob(root, fixture.lockPath, inputs, root.resolve("o"), MACOS_METAL),
                    mac,
                )
            }
        assertTrue("Native build blocked" in blocked.message.orEmpty())
        assertEquals(null, HostPlatform("Windows 11", "aarch64").target)
    }

    @Test
    fun buildVerifiesSdkAndToolsThenRecordsEvidence() {
        fixture.write("inputs/sdk/include/triton.h")
        fixture.write("kernels/triton-metal-backend/CMakeLists.txt")
        val tools = buildJsonObject { put("cmake", "3.31") }

        fun lockWith(sdkHash: String) =
            lockJson(
                mac =
                    platformConfig(
                        "14.0",
                        extra =
                            mapOf(
                                "sdk" to
                                    buildJsonObject {
                                        put("path", "sdk")
                                        put("treeSha256", sdkHash)
                                    },
                                "tools" to tools,
                                "cmakePrefixes" to strings("sdk"),
                            ),
                    ),
            )
        val mac = HostPlatform("Mac OS X", "aarch64")
        fixture.writeLock(lockWith("0".repeat(64)))
        assertFailsWith<NativeBundleException> {
            host.nativeBuild(
                NativeJob(root, fixture.lockPath, inputs, root.resolve("o"), MACOS_METAL),
                mac,
            )
        }
        fixture.writeLock(lockWith(treeHash(inputs.resolve("sdk"))))
        val versions =
            NativeHost(run = {
                calls += it
                if (it[1] == "--version") "cmake version 3.31.0" else ""
            })
        versions.nativeBuild(NativeJob(root, fixture.lockPath, inputs, root.resolve("o"), MACOS_METAL), mac)
        val configure = calls.first { it.contains("-S") }
        assertTrue("-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0" in configure)
        assertTrue("-DCMAKE_PREFIX_PATH=${inputs.resolve("sdk")}" in configure)
        val evidence = readJsonObject(root.resolve("o/build-evidence.json"))
        assertEquals(digest(fixture.lockPath), evidence["lockSha256"].stringOrNull())
        assertEquals(treeHash(root.resolve("kernels")), evidence["sourceSha256"].stringOrNull())
        val mismatch = NativeHost(run = { "cmake version 4.0" })
        assertFailsWith<NativeBundleException> {
            mismatch.nativeBuild(NativeJob(root, fixture.lockPath, inputs, root.resolve("o2"), MACOS_METAL), mac)
        }
    }

    @Test
    fun acquisitionIsOfflineByDefault() {
        val spec =
            buildJsonObject {
                put("path", "missing")
                put("sha256", "0".repeat(64))
                put("url", "https://example.invalid/input")
            }
        fixture.writeLock(lockJson(mac = platformConfig("14.0", JsonArray(listOf(spec)))))
        var downloads = 0
        val error = assertFailsWith<NativeBundleException> { acquire(fixture.lockPath, root, MACOS_METAL) { _, _ -> downloads++ } }
        assertTrue("allow-download" in error.message.orEmpty())
        assertEquals(0, downloads)
    }

    @Test
    fun acquisitionVerifiesDownloadsAndPresentInputs() {
        val payload = fixture.write("payload", "bytes")
        val good =
            buildJsonObject {
                put("path", "fetched/input")
                put("sha256", digest(payload))
                put("url", "https://example.invalid/input")
            }
        fixture.writeLock(lockJson(mac = platformConfig("14.0", JsonArray(listOf(good)))))
        acquire(
            fixture.lockPath,
            inputs,
            MACOS_METAL,
            allowDownload = true,
        ) { _, target -> Files.copy(payload, target, java.nio.file.StandardCopyOption.REPLACE_EXISTING) }
        assertEquals("bytes", Files.readString(inputs.resolve("fetched/input")))
        acquire(fixture.lockPath, inputs, MACOS_METAL) { _, _ -> error("present inputs are only verified") }
        Files.writeString(inputs.resolve("fetched/input"), "tampered")
        assertFailsWith<NativeBundleException> { acquire(fixture.lockPath, inputs, MACOS_METAL) { _, _ -> } }
        Files.delete(inputs.resolve("fetched/input"))
        assertFailsWith<NativeBundleException> {
            acquire(fixture.lockPath, inputs, MACOS_METAL, allowDownload = true) { _, t -> Files.writeString(t, "evil") }
        }
        Files.list(inputs.resolve("fetched")).use { assertEquals(0, it.count(), "rejected downloads leave nothing behind") }
    }

    @Test
    fun auditRecordsObservationsWithoutApproval() {
        fixture.write("sdk/lib/libgood.so")
        fixture.write("sdk/lib/libbad.so.1")
        fixture.write("sdk/readme.txt")
        val auditing =
            NativeHost(run = { "" }, inspect = { path, _ ->
                if (path.fileName.toString() ==
                    "libbad.so.1"
                ) {
                    throw NativeBundleException("Wrong ELF architecture")
                } else {
                    BinaryInfo(baseline = "2.17", symbolVersions = listOf("GLIBCXX_3.4"))
                }
            })
        val jar = root.resolve("sdk/native.jar")
        org.apache.commons.compress.archivers.zip.ZipArchiveOutputStream(jar.toFile()).use { out ->
            out.putArchiveEntry(
                org.apache.commons.compress.archivers.zip
                    .ZipArchiveEntry("linux/libjar.so"),
            )
            out.write("x".toByteArray())
            out.closeArchiveEntry()
        }
        val report = root.resolve("audit/report.json")
        auditing.audit(listOf(root.resolve("sdk")), LINUX_CUDA, report)
        val observations = readJsonObject(report).getValue("observations").jsonArray.map { it.jsonObject }
        assertEquals(listOf("libbad.so.1", "libgood.so", "native.jar", "native.jar"), observations.map { it["input"].stringOrNull() })
        assertEquals("Wrong ELF architecture", observations[0]["error"].stringOrNull())
        assertEquals("linux/libjar.so", observations[3]["entry"].stringOrNull())
        assertEquals("false", readJsonObject(report)["releaseApproved"].toString())
    }

    private fun devInputs() {
        fixture.write("repo/native/dependencies.lock.json", formatJson(lockJson()))
        fixture.write("inputs/sdk/include/triton.h")
        fixture.write("inputs/LICENSE")
        fixture.write("inputs/lib/libtritonserver.dylib")
        fixture.write("inputs/search/libprotobuf.dylib")
        val config =
            buildJsonObject {
                put("sdk", "sdk")
                put("tools", buildJsonObject { put("cmake", "3.31") })
                put("searchDirs", strings("search"))
                put(
                    "artifacts",
                    JsonArray(
                        listOf(
                            buildJsonObject {
                                put("component", "triton")
                                put("version", "2.71")
                                put("provenance", "local")
                                put("path", "lib/libtritonserver.dylib")
                                put("destination", "lib/libtritonserver.dylib")
                                put(
                                    "licenses",
                                    JsonArray(
                                        listOf(
                                            buildJsonObject {
                                                put("path", "LICENSE")
                                                put("destination", "licenses/triton-LICENSE")
                                            },
                                        ),
                                    ),
                                )
                            },
                        ),
                    ),
                )
            }
        fixture.write("inputs/devlock-inputs.json", formatJson(config))
    }

    @Test
    fun devlockWritesAnUnapprovedObservedLock() {
        devInputs()
        val observing = NativeHost(run = { "" }, inspect = { _, _ -> BinaryInfo(listOf("/usr/lib/libSystem.B.dylib"), baseline = "15.0") })
        val output = root.resolve("dev.lock.json")
        observing.devlock(root.resolve("repo"), inputs, output, MACOS_METAL)
        val lock = readLock(output)
        assertEquals("false", lock["approved"].toString())
        val mac =
            lock
                .getValue("platforms")
                .jsonObject
                .getValue(MACOS_METAL)
                .jsonObject
        assertEquals("15.0", mac["minimumOs"].stringOrNull())
        assertEquals("false", mac["releaseApproved"].toString())
        assertEquals(treeHash(inputs.resolve("sdk")), mac.getValue("sdk").jsonObject["treeSha256"].stringOrNull())
        assertEquals(1, mac.getValue("artifacts").jsonArray.size)
        assertTrue(
            mac
                .getValue("blockers")
                .jsonArray
                .last()
                .jsonPrimitive.content
                .startsWith("Development inputs only"),
        )
    }

    @Test
    fun devlockRequiresLicenseEvidenceForDiscoveredDependencies() {
        devInputs()
        val observing =
            NativeHost(run = { "" }, inspect = { path, _ ->
                if (path.fileName.toString() ==
                    "libtritonserver.dylib"
                ) {
                    BinaryInfo(listOf("@rpath/libprotobuf.dylib"), baseline = "14.0")
                } else {
                    BinaryInfo(baseline = "14.0")
                }
            })
        val error =
            assertFailsWith<NativeBundleException> {
                observing.devlock(
                    root.resolve("repo"),
                    inputs,
                    root.resolve("dev.json"),
                    MACOS_METAL,
                )
            }
        assertTrue("No license/notice evidence found for @rpath/libprotobuf.dylib" in error.message.orEmpty())
        val unresolved = NativeHost(run = { "" }, inspect = { _, _ -> BinaryInfo(listOf("@rpath/libmissing.dylib"), baseline = "14.0") })
        val missing =
            assertFailsWith<NativeBundleException> {
                unresolved.devlock(
                    root.resolve("repo"),
                    inputs,
                    root.resolve("dev.json"),
                    MACOS_METAL,
                )
            }
        assertTrue("add its directory to searchDirs" in missing.message.orEmpty())
    }
}
