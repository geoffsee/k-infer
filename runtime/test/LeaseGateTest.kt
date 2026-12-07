package org.gsio.kkt.runtime

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class LeaseGateTest {
    @Test
    fun leasesAreSharedAndCountedOnce() {
        val gate = LeaseGate()
        val first = assertNotNull(gate.tryAcquire())
        val second = assertNotNull(gate.tryAcquire())
        assertEquals(2, gate.openLeases)
        first.close()
        first.close()
        assertEquals(1, gate.openLeases, "closing a lease twice releases it once")
        second.close()
        assertEquals(0, gate.openLeases)
    }

    @Test
    fun closingWaitsForOpenLeasesAndRefusesNewOnes() {
        val gate = LeaseGate()
        val lease = assertNotNull(gate.tryAcquire())
        val closing = CountDownLatch(1)
        val closed = CountDownLatch(1)
        val closer =
            thread {
                closing.countDown()
                assertTrue(gate.closeAndAwait())
                closed.countDown()
            }
        assertTrue(closing.await(5, TimeUnit.SECONDS))
        assertFalse(closed.await(200, TimeUnit.MILLISECONDS), "close must wait for the open lease")
        assertNull(gate.tryAcquire(), "no new leases once closing has begun")
        lease.close()
        assertTrue(closed.await(5, TimeUnit.SECONDS), "close completes after the lease is released")
        closer.join()
        assertFalse(gate.closeAndAwait(), "a second close is a no-op")
    }
}
