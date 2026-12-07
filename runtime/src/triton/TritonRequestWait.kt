package org.gsio.kkt.runtime

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.future.await
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeoutException
import kotlin.time.Duration

internal suspend fun <T : Any> awaitTritonResponse(
    response: CompletableFuture<T>,
    timeout: Duration,
    timeoutMessage: String,
    abandon: () -> Unit,
): T {
    val result =
        try {
            withTimeoutOrNull(timeout) { response.await() }
        } catch (cancelled: CancellationException) {
            abandon()
            throw cancelled
        }
    return result ?: run {
        abandon()
        throw TimeoutException(timeoutMessage)
    }
}

/** Returns a response only if normal completion won the race with abandonment. */
internal fun <T> CompletableFuture<T>.abandonResponse(): T? {
    if (completeExceptionally(CancellationException("Caller stopped waiting")) || isCompletedExceptionally) return null
    return getNow(null)
}
