package org.gsio.kkt.runtime

import org.gsio.kkt.GenerationMetrics
import kotlin.test.Test
import kotlin.test.assertEquals

class MetricsParserTest {
    @Test
    fun parsesEveryMetricAndPreservesRawPayload() {
        val raw = """{"prompt_tokens":2,"generated_tokens":3,"ttft_ms":4.5,"total_ms":5.5,
            "output_tokens_per_sec":6.5,"input_tokens_per_sec":7.5,"unknown":true}"""
        assertEquals(GenerationMetrics(2, 3, 4.5, 5.5, 6.5, 7.5, 8.5, raw), MetricsParser.fromMetalJson(raw, 8.5))
    }

    @Test
    fun malformedMissingAndWronglyTypedMetricsAreOptional() {
        listOf(null, "", " ", "{", "[]", """{"prompt_tokens":{}}""").forEach { raw ->
            assertEquals(GenerationMetrics(jniRoundTripMs = 1.0, rawJson = raw), MetricsParser.fromMetalJson(raw, 1.0))
        }
        val raw = """{"prompt_tokens":"no","generated_tokens":null,"ttft_ms":"no","total_ms":null}"""
        assertEquals(GenerationMetrics(rawJson = raw), MetricsParser.fromMetalJson(raw, null))
    }

    @Test
    fun usageTotalsAndNoopMeterAreSafe() {
        val usage = Usage("echo", "tiny", 2, 3, 4)
        assertEquals(5, usage.totalTokens)
        assertEquals(0, Usage("echo", "tiny").totalTokens)
        Meter.None.record(usage)
    }
}
