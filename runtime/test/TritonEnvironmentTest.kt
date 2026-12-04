package org.gsio.kkt.runtime

import java.nio.file.Files
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class TritonEnvironmentTest {
    private fun hasExplicitNativeOverrides() =
        System.getenv().keys.any { it == "TRITON_HOME" || it == "TRITON_RUNTIME_DIR" || it == "TRITON_BACKEND_DIR" }

    @Test
    fun repositoryWithoutAConfiguredModelYieldsNoService() {
        val updates = mutableListOf<TritonLoadUpdate>()
        val service =
            TritonMetalService.tryCreateFromEnvironment(
                explicitModelRepo = createTempDirectory("kinfer-empty-repo").toString(),
                explicitBackendDir = null,
                modelName = null,
                onProgress = { updates += it },
            )
        assertNull(service, "an empty repository cannot start a local service")
        assertEquals(listOf("resolve", "resolve"), updates.map { it.stage })
        assertEquals("No Triton model (config.pbtxt) found in repository.", updates.last().message)
    }

    @Test
    fun missingModelDirectoryForAnExplicitNameYieldsNoService() {
        val repository = createTempDirectory("kinfer-repo")
        Files.createDirectories(repository.resolve("chat-model"))
        Files.write(repository.resolve("chat-model/config.pbtxt"), "name: \"chat-model\"\n".toByteArray())
        val updates = mutableListOf<TritonLoadUpdate>()
        val service =
            TritonMetalService.tryCreateFromEnvironment(
                explicitModelRepo = repository.toString(),
                explicitBackendDir = null,
                modelName = "other-model",
                onProgress = { updates += it },
            )
        assertNull(service)
        assertEquals("Model directory `other-model` missing.", updates.last().message)
    }

    @Test
    fun aResolvedModelWithoutANativeBundleReportsTheProvisioningFailure() {
        // An explicitly selected runtime could provide a loadable bundle on the developer machine.
        if (hasExplicitNativeOverrides()) return
        val repository = createTempDirectory("kinfer-repo")
        Files.createDirectories(repository.resolve("chat-model/1"))
        Files.write(repository.resolve("chat-model/config.pbtxt"), "name: \"chat-model\"\n".toByteArray())
        Files.write(repository.resolve("chat-model/1/model-00001.safetensors"), ByteArray(4096))
        val updates = mutableListOf<TritonLoadUpdate>()
        val service =
            TritonMetalService.tryCreateFromEnvironment(
                explicitModelRepo = repository.toString(),
                explicitBackendDir = null,
                modelName = null,
                onProgress = { updates += it },
            )
        assertNull(service, "no native bundle is embedded in the test runtime")
        assertEquals(listOf("resolve", "resolve", "resolve", "provision", "failed"), updates.map { it.stage })
        assertEquals("Found `chat-model` (4.0 KB)…", updates[1].message)
        assertEquals(4096L, updates[1].totalBytes)
        val failure = updates.last()
        assertEquals(0, failure.percent)
        assertTrue(failure.message.isNotBlank(), "the failure reason is reported to the progress listener")
    }
}
