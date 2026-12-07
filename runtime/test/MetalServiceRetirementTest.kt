package org.gsio.kkt.runtime

import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class MetalServiceRetirementTest {
    @Test
    fun retirementAfterExecutorShutdownClosesInlineExactlyOnce() {
        val loader = MetalModelLoader(RuntimeConfig(initialBackend = PreferredBackend.Echo), null)
        loader.close()
        var closes = 0
        val caller = Thread.currentThread()
        loader.retireService {
            assertEquals(caller, Thread.currentThread(), "rejected retirement closes on its caller")
            closes++
        }
        loader.close()
        assertEquals(1, closes, "detached service has exactly one close owner")
    }

    @Test
    fun retirementDoesNotBlockTheGenerationContinuationOrLoseCleanupOnShutdown() {
        val config = RuntimeConfig(initialBackend = PreferredBackend.Echo)
        val loader = MetalModelLoader(config, null)
        val gate = LeaseGate()
        val lease = assertNotNull(gate.tryAcquire())
        val retired = CountDownLatch(1)
        val caller = Executors.newSingleThreadExecutor { task -> Thread(task).apply { isDaemon = true } }
        try {
            caller
                .submit {
                    runBlocking {
                        val generation = async { lease.use { "generated" } }
                        // The generation continuation needs this same caller thread to release
                        // its lease. Inline retirement would prevent it from ever resuming.
                        loader.retireService {
                            if (gate.closeAndAwait()) retired.countDown()
                        }
                        loader.close()
                        assertEquals("generated", generation.await())
                    }
                }.get(5, TimeUnit.SECONDS)
            assertTrue(retired.await(5, TimeUnit.SECONDS), "executor shutdown preserves the retirement task")
        } finally {
            lease.close()
            loader.close()
            caller.shutdownNow()
            assertTrue(caller.awaitTermination(5, TimeUnit.SECONDS), "caller cleanup is bounded")
        }
    }
}
