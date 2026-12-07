package org.gsio.kkt.runtime

import kotlinx.coroutines.runBlocking
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.test.fail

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
        val closed = CountDownLatch(1)
        val closer =
            thread(isDaemon = true) {
                assertTrue(gate.closeAndAwait())
                closed.countDown()
            }
        try {
            awaitClosing(gate)
            assertEquals(1L, closed.count, "close must wait for the open lease")
            val probe = gate.tryAcquire()
            probe?.close()
            assertNull(probe, "no new leases once closing has begun")
        } finally {
            lease.close()
            closer.join(5000)
        }
        assertTrue(closed.await(5, TimeUnit.SECONDS), "close completes after the lease is released")
        assertFalse(closer.isAlive, "closer cleanup is bounded")
        assertFalse(gate.closeAndAwait(), "a second close is a no-op")
    }

    @Test
    fun interruptedCloseStillOwnsCleanupAndPreservesInterrupt() {
        val gate = LeaseGate()
        val lease = assertNotNull(gate.tryAcquire())
        val cleaned = CountDownLatch(1)
        val interrupted = CountDownLatch(1)
        val closer =
            thread(isDaemon = true) {
                if (gate.closeAndAwait()) cleaned.countDown()
                if (Thread.currentThread().isInterrupted) interrupted.countDown()
            }
        try {
            awaitClosing(gate)
            closer.interrupt()
            assertEquals(1L, cleaned.count, "cleanup waits for the lease despite interruption")
            assertNull(gate.tryAcquire())
        } finally {
            lease.close()
            closer.join(5000)
        }
        assertFalse(closer.isAlive)
        assertEquals(0L, cleaned.count, "the original close owner completes teardown")
        assertEquals(0L, interrupted.count, "interrupt status is retained")
    }

    @Test
    fun existingLeaseSurvivesClosingButDirectAndInvalidLeasesAreRejected() =
        runBlocking<Unit> {
            val gate = LeaseGate()
            val lease = assertNotNull(gate.tryAcquire())
            val closer = thread(isDaemon = true) { gate.closeAndAwait() }
            try {
                awaitClosing(gate)
                assertEquals("generated", gate.infer(lease) { "generated" })
                assertFailsWith<IllegalStateException> { gate.infer { fail("must not execute") } }
                assertFailsWith<IllegalStateException> { LeaseGate().infer(lease) { fail("wrong service") } }
                lease.close()
                assertFailsWith<IllegalStateException> { gate.infer(lease) { fail("released lease") } }
            } finally {
                lease.close()
                closer.join(5000)
            }
            assertFalse(closer.isAlive)
        }

    private fun awaitClosing(gate: LeaseGate) {
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while (!gate.isClosing && System.nanoTime() < deadline) Thread.yield()
        assertTrue(gate.isClosing, "closer entered the gate before assertions")
    }
}
