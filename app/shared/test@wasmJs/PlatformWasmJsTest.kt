package org.gsio.kkt

import kotlin.test.Test
import kotlin.test.assertTrue

class PlatformWasmJsTest {
    @Test
    fun platformNameIsReported() {
        assertTrue(getPlatform().name.isNotBlank())
    }
}
