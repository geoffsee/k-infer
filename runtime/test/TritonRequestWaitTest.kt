package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeoutException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

class TritonRequestWaitTest {
    @Test
    fun serviceDeadlineIsTimeoutWithoutCancellationCause() =
        runBlocking<Unit> {
            val response = CompletableFuture<String>()
            var abandoned = 0
            val error =
                assertFailsWith<TimeoutException> {
                    awaitTritonResponse(response, 20.milliseconds, "service deadline") {
                        abandoned++
                        response.abandonResponse()
                    }
                }
            assertEquals("service deadline", error.message)
            assertNull(error.cause)
            assertEquals(1, abandoned)
            assertTrue(response.isCancelled)
        }

    @Test
    fun callersDeadlineRemainsCallerCancellation() =
        runBlocking<Unit> {
            val response = CompletableFuture<String>()
            var abandoned = 0
            assertFailsWith<TimeoutCancellationException> {
                withTimeout(20.milliseconds) {
                    awaitTritonResponse(response, 5.seconds, "wrong service deadline") {
                        abandoned++
                        response.abandonResponse()
                    }
                }
            }
            assertEquals(1, abandoned)
        }

    @Test
    fun abandonmentOnlyReturnsNormallyCompletedResponses() {
        val cancelled = CompletableFuture<String>().also { it.cancel(false) }
        val failed = CompletableFuture<String>().also { it.completeExceptionally(IllegalStateException("null response")) }
        assertNull(cancelled.abandonResponse())
        assertNull(failed.abandonResponse())
        val pending = CompletableFuture<String>()
        assertNull(pending.abandonResponse())
        assertTrue(!pending.complete("late response"), "late callback retains ownership and deletes its response")
        assertEquals("completed response", CompletableFuture.completedFuture("completed response").abandonResponse())
    }

    @Test
    fun successfulResponseAndExplicitCancellationKeepTheirIdentity() =
        runBlocking<Unit> {
            assertEquals(
                "reply",
                awaitTritonResponse(CompletableFuture.completedFuture("reply"), 1.seconds, "timeout") { error("must not abandon") },
            )
            val cancelled = CompletableFuture<String>().also { it.cancel(false) }
            var abandoned = false
            assertFailsWith<CancellationException> {
                awaitTritonResponse(cancelled, 1.seconds, "timeout") { abandoned = true }
            }
            assertTrue(abandoned)
        }
}
