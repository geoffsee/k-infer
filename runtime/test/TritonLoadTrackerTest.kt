package org.gsio.kkt.runtime

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

private class RecordedUpdate(
    val stage: String,
    val message: String,
    val percent: Int,
    val bytesLoaded: Long?,
    val etaMs: Long?,
)

class TritonLoadTrackerTest {
    private val inventory =
        ModelWeightInventory.Inventory(
            totalBytes = 1_000L,
            files = linkedMapOf("model-00001.safetensors" to 600L, "model-00002.safetensors" to 400L),
        )

    private val updates = mutableListOf<RecordedUpdate>()

    private fun tracker(
        modelName: String = "chat-model",
        inventory: ModelWeightInventory.Inventory = this.inventory,
    ) = TritonServerLoadTracker(modelName, inventory, "Loading weights") { stage, message, percent, bytes, eta ->
        updates += RecordedUpdate(stage, message, percent, bytes, eta)
    }

    @Test
    fun weightFileMentionsCreditBytesExactlyOnce() {
        val tracker = tracker()
        tracker.onLogLine("")
        tracker.onLogLine("   ")
        assertTrue(updates.isEmpty(), "blank lines must not publish progress")

        tracker.onLogLine("I0101 loading /models/chat-model/1/model-00001.safetensors now")
        val first = updates.single()
        assertEquals("server", first.stage)
        assertEquals(600L, first.bytesLoaded)
        assertEquals(TRITON_PERCENT_WEIGHTS_START + 36, first.percent)
        assertEquals("Loading weights\nmodel-00001.safetensors\n600 B / 1000 B", first.message)
        assertNotNull(first.etaMs, "an incomplete load reports a remaining-time estimate")

        tracker.onLogLine("I0102 loading MODEL-00001.SAFETENSORS again")
        assertEquals(1, updates.size, "a weight file is credited only once")

        tracker.onLogLine("I0103 loading model-00002.safetensors now")
        val second = updates.last()
        assertEquals(1_000L, second.bytesLoaded)
        assertEquals(TRITON_PERCENT_WEIGHTS_MAX, second.percent)
        assertNull(second.etaMs, "a completed byte count has no remaining time")
    }

    @Test
    fun keywordProgressNeverRegressesBelowTheBytesAlreadySeen() {
        val tracker = tracker()
        tracker.onLogLine("loading model-00001.safetensors")
        val afterWeights = updates.last().percent
        tracker.onLogLine("reading tokenizer.json")
        assertEquals(afterWeights, updates.last().percent, "percent must not fall back to the keyword floor")
        assertEquals("Loading weights\ntokenizer\n600 B / 1000 B", updates.last().message)
        tracker.onLogLine("successfully loaded 'chat-model' version 1")
        assertEquals(80, updates.last().percent)
        tracker.onLogLine("completely unrelated chatter")
        assertEquals(3, updates.size, "unrecognised lines publish nothing")
    }

    @Test
    fun trackerWithoutAnInventoryStillReportsKeywordStages() {
        val tracker = tracker(inventory = ModelWeightInventory.Inventory(0L, emptyMap()))
        tracker.onLogLine("backend metal initialised")
        val update = updates.single()
        assertEquals(40, update.percent)
        assertEquals("Loading weights\nMetal backend", update.message)
        assertNull(update.bytesLoaded, "no byte counts are reported without a weight inventory")
        assertNull(update.etaMs)
    }

    @Test
    fun teedStdoutIsObservedAndRestored() {
        val tracker = tracker()
        val originalOut = System.out
        val originalErr = System.err
        tracker.start()
        try {
            println("I0104 loading model-00002.safetensors from disk")
            System.err.println("backend metal ready")
        } finally {
            tracker.stop()
        }
        assertSame(originalOut, System.out, "stdout must be restored")
        assertSame(originalErr, System.err, "stderr must be restored")
        assertTrue(
            updates.any { it.bytesLoaded == 400L && it.message.contains("model-00002.safetensors") },
            "the teed stdout line was not observed: ${updates.map { it.message }}",
        )
    }
}
