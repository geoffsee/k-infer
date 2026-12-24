package org.gsio.kkt.gateway

import kotlinx.serialization.json.Json
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class DecodeStreamTest {
    private val json = Json { ignoreUnknownKeys = true }

    @Test
    fun skipsNonDataLinesAndDone() {
        assertNull(decodeStreamPiece(json, ""))
        assertNull(decodeStreamPiece(json, ": ping"))
        assertNull(decodeStreamPiece(json, "data:"))
        assertFailsWith<StreamDone> { decodeStreamPiece(json, "data: [DONE]") }
    }

    @Test
    fun readsDeltaContent() {
        val line = """data: {"choices":[{"delta":{"content":"hi"}}]}"""
        assertEquals("hi", decodeStreamPiece(json, line))
    }

    @Test
    fun surfacesChunkError() {
        val line = """data: {"choices":[],"error":{"message":"overloaded"}}"""
        val error = assertFailsWith<GatewayException> { decodeStreamPiece(json, line) }
        assertEquals("overloaded", error.detail)
    }
}
