package org.gsio.kkt.runtime

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class TritonSupportTest {
    private fun modelRepository(vararg models: String): Path {
        val repository = createTempDirectory("kinfer-repo")
        models.forEach { name ->
            Files.createDirectories(repository.resolve(name))
            Files.write(repository.resolve("$name/config.pbtxt"), "name: \"$name\"\n".toByteArray())
        }
        return repository
    }

    @Test
    fun elapsedMillisecondsGrowWithWallClock() {
        val started = System.nanoTime() - 5_000_000L
        val elapsed = tritonElapsedMs(started)
        assertTrue(elapsed >= 5.0, "expected at least 5 ms, got $elapsed")
        assertTrue(elapsed < 60_000.0, "implausible elapsed time $elapsed")
    }

    @Test
    fun sizeAnnotatedMessageOnlyMentionsKnownTotals() {
        assertEquals("Found `chat-model`…", tritonSizeAnnotatedMessage("Found `chat-model`", 0L))
        assertEquals("Found `chat-model` (1.0 KB)…", tritonSizeAnnotatedMessage("Found `chat-model`", 1024L))
    }

    @Test
    fun weightPercentSpansTheLoadingBandAndFallsBackWithoutATotal() {
        assertEquals(42, tritonWeightPercent(loadedBytes = 10L, totalBytes = 0L, fallback = 42))
        assertEquals(TRITON_PERCENT_WEIGHTS_START, tritonWeightPercent(0L, 1_000L, fallback = 1))
        assertEquals(TRITON_PERCENT_WEIGHTS_START + 30, tritonWeightPercent(500L, 1_000L, fallback = 1))
        assertEquals(TRITON_PERCENT_WEIGHTS_MAX, tritonWeightPercent(1_000L, 1_000L, fallback = 1))
        // Over-reported progress never exceeds the band.
        assertEquals(TRITON_PERCENT_WEIGHTS_MAX, tritonWeightPercent(5_000L, 1_000L, fallback = 1))
    }

    @Test
    fun etaIsEstimatedOnlyWhileLoadingIsInFlight() {
        assertNull(tritonLoadEtaMs(loadedBytes = 50L, totalBytes = null, elapsedMs = 10L))
        assertNull(tritonLoadEtaMs(loadedBytes = 0L, totalBytes = 100L, elapsedMs = 10L))
        assertNull(tritonLoadEtaMs(loadedBytes = 100L, totalBytes = 100L, elapsedMs = 10L))
        // 25 bytes in 10 ms leaves 75 bytes, so roughly 30 ms remain.
        assertEquals(30L, tritonLoadEtaMs(loadedBytes = 25L, totalBytes = 100L, elapsedMs = 10L))
        // A zero elapsed time is treated as one millisecond rather than dividing by zero.
        assertEquals(3L, tritonLoadEtaMs(loadedBytes = 25L, totalBytes = 100L, elapsedMs = 0L))
    }

    @Test
    fun logLinesMapToPercentFloorsAndDetails() {
        assertEquals(45 to "tokenizer", tritonLogLineProgress("Loading tokenizer.json", "chat-model"))
        assertEquals(40 to "Metal backend", tritonLogLineProgress("backend METAL ready", "chat-model"))
        assertEquals(40 to "CUDA backend", tritonLogLineProgress("backend cuda ready", "chat-model"))
        assertEquals(80 to null, tritonLogLineProgress("successfully loaded 'chat-model'", "chat-model"))
        assertEquals(80 to null, tritonLogLineProgress("model load completed", "chat-model"))
        assertEquals(50 to null, tritonLogLineProgress("preparing chat-model for loading", "chat-model"))
        assertNull(tritonLogLineProgress("unrelated server chatter", "chat-model"))
        assertNull(tritonLogLineProgress("qwen3 mentioned without a verb", "qwen3"))
    }

    @Test
    fun loadMessageAppendsDetailAndByteCounts() {
        assertEquals("Loading…", tritonLoadMessage("Loading…", null, 0L, null))
        assertEquals("Loading…\nweights.safetensors", tritonLoadMessage("Loading…", "weights.safetensors", 0L, null))
        assertEquals(
            "Loading…\nweights.safetensors\n1.0 KB / 2.0 KB",
            tritonLoadMessage("Loading…", "weights.safetensors", 1024L, 2048L),
        )
    }

    @Test
    fun repositoryCandidatesPreferTheExplicitPathAndAreAbsolute() {
        val candidates = tritonRepositoryCandidates("relative/models")
        assertEquals(4, candidates.size)
        assertTrue(candidates.all { it.isAbsolute }, "$candidates")
        assertEquals(Path.of("relative/models").toAbsolutePath().normalize(), candidates.first())
        // Blank explicit values are dropped instead of resolving to the working directory.
        assertEquals(3, tritonRepositoryCandidates("  ").size)
        assertEquals(3, tritonRepositoryCandidates(null).size)
        val repository = modelRepository("chat-model")
        assertEquals(repository.toAbsolutePath().normalize(), resolveTritonRepository(repository.toString()))
    }

    @Test
    fun modelNameResolutionPrefersTheRequestedNameThenTheFirstConfiguredModel() {
        val repository = modelRepository("zeta-model", "alpha-model")
        Files.createDirectories(repository.resolve("not-a-model"))
        assertEquals("alpha-model", resolveTritonModelName(repository, null))
        assertEquals("alpha-model", resolveTritonModelName(repository, "   "))
        assertEquals("requested", resolveTritonModelName(repository, "requested"))
        assertNull(resolveTritonModelName(createTempDirectory("kinfer-empty"), null))
    }

    @Test
    fun selectionReportsTheResolvedModelAndItsInventory() {
        val repository = modelRepository("chat-model")
        Files.createDirectories(repository.resolve("chat-model/1"))
        Files.write(repository.resolve("chat-model/1/model-00001.safetensors"), ByteArray(2048))
        val events = mutableListOf<Triple<String, String, Int>>()
        val selection =
            selectTritonModel(repository.toString(), null) { stage, message, percent, _ ->
                events += Triple(stage, message, percent)
            }
        assertNotNull(selection)
        assertEquals("chat-model", selection.modelName)
        assertEquals(repository.toAbsolutePath().normalize(), selection.repository)
        assertEquals(2048L, selection.inventory.totalBytes)
        assertEquals(
            listOf(
                Triple("resolve", "Resolving model repository…", TRITON_PERCENT_RESOLVE_REPOSITORY),
                Triple("resolve", "Found `chat-model` (2.0 KB)…", TRITON_PERCENT_RESOLVE_INVENTORY),
                Triple("resolve", "Locating local Triton backend for `chat-model`…", TRITON_PERCENT_PROVISION),
            ),
            events,
        )
    }

    @Test
    fun selectionReportsWhyNoModelCouldBeLoaded() {
        val empty = createTempDirectory("kinfer-empty-repo")
        val messages = mutableListOf<String>()
        val record: (String, String, Int, Long?) -> Unit = { _, message, _, _ -> messages += message }

        assertNull(selectTritonModel(empty.toString(), null, record))
        assertEquals("No Triton model (config.pbtxt) found in repository.", messages.last())

        val repository = modelRepository("chat-model")
        assertNull(selectTritonModel(repository.toString(), "absent-model", record))
        assertEquals("Model directory `absent-model` missing.", messages.last())

        // The explicit path is never invented when it does not exist; only existing candidates win.
        val selection = selectTritonModel("/nonexistent/k-infer-models", null, record)
        assertTrue(
            selection == null || selection.repository == resolveTritonRepository(null),
            "an unusable explicit repository must not be selected: $selection",
        )
        if (resolveTritonRepository(null) == null) {
            assertEquals("No model repository found.", messages.last())
        }
    }
}
