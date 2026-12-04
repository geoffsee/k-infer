package org.gsio.kkt

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class PresentationTest {
    @Test
    fun healthAndMetricFormatting() {
        val health = ServerHealthResponse(mode = "echo")
        assertEquals("Backend: echo", healthStatus(health))
        assertEquals("hint", healthStatus(health.copy(setupHints = listOf("hint"))))
        assertEquals("Loading model…", healthStatus(health.copy(modelLoad = ModelLoadProgress(state = "loading"))))
        assertEquals(
            "failed — detail",
            healthStatus(
                health.copy(
                    modelLoad =
                        ModelLoadProgress(
                            state = "failed",
                            message = "failed",
                            error = "detail",
                        ),
                ),
            ),
        )
        assertEquals("", healthStatus(health.copy(modelLoad = ModelLoadProgress(state = "cancelled"))))
        assertEquals(
            "Backend: echo · last load 12ms",
            healthStatus(
                health.copy(
                    modelLoad = ModelLoadProgress(state = "ready", lastLoadMs = 12),
                ),
            ),
        )
        assertEquals(
            "hint · last load 14ms",
            healthStatus(
                health.copy(
                    setupHints = listOf("hint"),
                    modelLoad = ModelLoadProgress(state = "ready"),
                    lastModelLoadMs = 14,
                ),
            ),
        )
        assertEquals("Backend: echo", healthStatus(health.copy(modelLoad = ModelLoadProgress(state = "ready"))))
        assertEquals("keys: none", keyStatus(health))
        assertEquals("keys: openai", keyStatus(health.copy(hasOpenAiKey = true)))
        assertEquals("keys: groq", keyStatus(health.copy(hasGroqKey = true)))
        assertEquals("keys: openai groq", keyStatus(health.copy(hasOpenAiKey = true, hasGroqKey = true)))
        assertEquals("", metricsStatus(GenerationMetrics()))
        assertEquals(
            "TTFT 2ms  3.3 tok/s  4 gen  total 5ms",
            metricsStatus(
                GenerationMetrics(
                    ttftMs = 2.8,
                    outputTokensPerSec = 3.26,
                    generatedTokens = 4,
                    totalMs = 5.8,
                ),
            ),
        )
        assertTrue(newSessionId().matches(Regex("session-[a-z0-9]{8}")))
    }

    @Test
    fun replyReducerRetainsHintsAndMetrics() {
        val reply = StreamingReply()
        assertNull(reply.accept(StreamEvent("unknown"), null))
        assertEquals("(empty reply)", reply.accept(StreamEvent("done"), null)?.text)
        assertEquals("", reply.accept(StreamEvent("token"), null)?.text)
        assertEquals("Request failed", reply.accept(StreamEvent("error"), null)?.text)
        assertEquals("Request failed", reply.accept(StreamEvent("error"), null)?.text)
        assertEquals("Request failed", reply.accept(StreamEvent("done"), null)?.text)
    }

    @Test
    fun byteEtaAndLoadMetadataFormatting() {
        assertEquals("0 B", formatBytes(0))
        assertEquals("1.0 KB", formatBytes(bytes = 1024))
        assertEquals("1.5 MB", formatBytes(bytes = 1572864))
        assertEquals("1.0 GB", formatBytes(bytes = 1073741824))
        assertEquals("1.0 TB", formatBytes(bytes = 1099511627776))
        assertEquals("0s", formatEta(-1))
        assertEquals("2s", formatEta(etaMs = 1500))
        assertEquals("1.5m", formatEta(etaMs = 90000))
        assertNull(formatBytePair(null, null))
        assertNull(formatBytePair(1, 0))
        assertNull(formatBytePair(1, -1))
        assertEquals("0 B / 1.0 KB", formatBytePair(loaded = null, total = 1024))
        assertEquals("", buildLoadMeta(null))
        assertEquals("", buildLoadMeta(ModelLoadProgress()))
        assertEquals(
            "50%  512 B / 1.0 KB  ETA 2s",
            buildLoadMeta(
                ModelLoadProgress(
                    percent = 50,
                    bytesLoaded = 512,
                    totalBytes = 1024,
                    etaMs = 2000,
                ),
            ),
        )
        assertEquals("ETA 0s", buildLoadMeta(ModelLoadProgress(etaMs = 0)))
        assertEquals("last load 5ms", buildLoadMeta(ModelLoadProgress(state = "ready", lastLoadMs = 5)))
        assertEquals("", buildLoadMeta(ModelLoadProgress(state = "loading", lastLoadMs = 5)))
        assertEquals("0 B / 1 B", buildLoadMeta(ModelLoadProgress(totalBytes = 1)))
        assertEquals("✓", stageMarker("done"))
        assertEquals("→", stageMarker("active"))
        assertEquals("✗", stageMarker("failed"))
        assertEquals("·", stageMarker("skipped"))
        assertEquals("○", stageMarker("pending"))
    }
}
