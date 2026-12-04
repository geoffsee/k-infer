package org.gsio.kkt

import kotlin.test.Test
import kotlin.test.assertTrue

class PlatformJvmTest {
    @Test
    fun platformNameIsReported() {
        assertTrue(getPlatform().name.isNotBlank())
    }
}
