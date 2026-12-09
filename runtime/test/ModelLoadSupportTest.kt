package org.gsio.kkt.runtime

import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ModelLoadSupportTest {
    @Test
    fun inventoryOnlyCountsDirectModelArtifacts() {
        val root = Files.createTempDirectory("inventory")
        try {
            assertEquals(ModelWeightInventory.Inventory(0, emptyMap()), ModelWeightInventory.scan(root, "missing"))
            val version = Files.createDirectories(root.resolve("model/1"))
            val included = listOf("weights.SAFETENSORS", "tokenizer.json", "config.json", "model.index.json", "model.GGUF")
            included.forEach { Files.write(version.resolve(it), byteArrayOf(1, 2, 3)) }
            Files.writeString(version.resolve("README.md"), "ignored")
            Files.createDirectories(version.resolve("subdir.safetensors"))
            val inventory = ModelWeightInventory.scan(root, "model")
            assertEquals(15L, inventory.totalBytes)
            assertEquals(included.associateWith { 3L }, inventory.files)
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun formatsBinaryUnitsAndOneDecimal() {
        val cases =
            mapOf(
                0L to "0 B",
                1023L to "1023 B",
                1024L to "1.0 KB",
                1536L to "1.5 KB",
                1_048_576L to "1.0 MB",
                1_073_741_824L to "1.0 GB",
                1_099_511_627_776L to "1.0 TB",
                1_125_899_906_842_624L to "1024.0 TB",
            )
        cases.forEach { (bytes, expected) -> assertEquals(expected, ModelWeightInventory.formatBytes(bytes)) }
    }

    @Test
    fun updatesAdvanceStagesRetainByteCountsAndClampPercent() {
        val builder = ModelLoadProgressBuilder("tiny")
        val initial = builder.snapshot("idle")
        assertEquals("tiny", initial.modelName)
        assertEquals("Starting…", initial.message)
        assertTrue(initial.stages.all { it.state == "pending" })
        assertNull(initial.lastLoadMs)
        val first = builder.applyUpdate(TritonLoadUpdate("resolve", "reading", -1, 100, 25, 42))
        assertEquals(0, first.percent)
        assertEquals(42L, first.etaMs)
        assertEquals("active", first.stages.first().state)
        val same = builder.applyUpdate(TritonLoadUpdate("resolve", "more", 2))
        assertNotNull(same.etaMs)
        assertEquals(100L, same.totalBytes)
        assertEquals(25L, same.bytesLoaded)
        val server = builder.applyUpdate(TritonLoadUpdate("server", "weights", 999))
        assertEquals(100, server.percent)
        assertEquals(listOf("done", "done", "done", "active"), server.stages.take(4).map { it.state })
        assertTrue(server.stages.first().durationMs!! >= 0)
        val ready = builder.snapshot("ready", "ready now", 123)
        assertEquals(100, ready.percent)
        assertEquals("done", ready.stage)
        assertEquals("ready now", ready.message)
        assertEquals(123L, ready.lastLoadMs)
        assertNull(ready.etaMs)
        assertTrue(ready.stages.all { it.state == "done" })
        assertNotNull(builder.snapshot("ready").lastLoadMs)
        assertTrue(builder.elapsedMs() >= 0)
        assertEquals("pending", initial.stages.first().state)
    }

    @Test
    fun terminalStatesAndUnknownStagesAreSafe() {
        for (state in listOf("failed", "cancelled")) {
            val builder = ModelLoadProgressBuilder()
            builder.applyUpdate(TritonLoadUpdate("jni", "bindings", 10))
            builder.stage = "extension"
            builder.error = "problem"
            val failed = builder.snapshot(state)
            assertEquals("failed", failed.stages.first { it.id == "jni" }.state)
            assertEquals("problem", failed.error)
            assertNull(failed.etaMs)
        }
        val manual = ModelLoadProgressBuilder("manual")
        manual.totalBytes = 10
        manual.bytesLoaded = 4
        manual.etaMs = 9
        manual.percent = 40
        manual.message = "custom"
        val manualSnapshot = manual.snapshot("loading")
        assertEquals(
            listOf<Any?>(10L, 4L, 9L, 40, "custom"),
            with(manualSnapshot) { listOf(totalBytes, bytesLoaded, etaMs, percent, message) },
        )
        assertEquals(listOf<Any?>(10L, 4L, 9L, 40, "custom"), with(manual) { listOf(totalBytes, bytesLoaded, etaMs, percent, message) })
        val unknown = ModelLoadProgressBuilder()
        unknown.applyUpdate(TritonLoadUpdate("extension", "custom", 5))
        assertTrue(unknown.snapshot("failed").stages.all { it.state == "pending" })
        assertTrue(unknown.snapshot("skipped").stages.all { it.state == "skipped" })
    }

    @Test
    fun etaIsOnlyEstimatedForIncompletePositiveProgress() {
        val builder = ModelLoadProgressBuilder()
        assertNull(builder.applyUpdate(TritonLoadUpdate("resolve", "none", 0)).etaMs)
        assertNull(builder.applyUpdate(TritonLoadUpdate("server", "empty", 0, 100, 0)).etaMs)
        assertNotNull(builder.applyUpdate(TritonLoadUpdate("server", "part", 50, 100, 50)).etaMs)
        assertNull(builder.applyUpdate(TritonLoadUpdate("server", "full", 100, 100, 100)).etaMs)
        assertNull(builder.applyUpdate(TritonLoadUpdate("server", "over", 100, 100, 101)).etaMs)
    }
}
