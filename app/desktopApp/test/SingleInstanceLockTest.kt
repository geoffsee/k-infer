package org.gsio.kkt

import java.nio.file.Files
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertNotNull
import kotlin.test.assertNull

class SingleInstanceLockTest {
    @Test
    fun secondHolderIsRefusedUntilTheFirstCloses() {
        val path = Files.createTempDirectory("k-infer-lock").resolve("nested/desktop.lock")
        val first = assertNotNull(SingleInstanceLock.acquire(listOf(path)))
        assertNull(SingleInstanceLock.acquire(listOf(path)))
        first.close()
        assertNotNull(SingleInstanceLock.acquire(listOf(path))).close()
    }

    @Test
    fun fallsBackWhenTheFirstLocationIsUnusable() {
        val directory = Files.createTempDirectory("k-infer-lock")
        val file = directory.resolve("plain-file").apply { writeText("") }
        val fallback = directory.resolve("fallback.lock")
        val lock = assertNotNull(SingleInstanceLock.acquire(listOf(file.resolve("desktop.lock"), fallback)))
        assertNull(SingleInstanceLock.acquire(listOf(fallback)))
        lock.close()
        assertNotNull(SingleInstanceLock.acquire(listOf(file.resolve("desktop.lock")))).close()
    }
}
