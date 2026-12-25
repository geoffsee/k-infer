package org.gsio.kkt

import java.util.concurrent.atomic.AtomicInteger

/** What this app knows about the server process it may own. */
internal data class ProcessView(
    val starting: Boolean = false,
    val owned: Boolean = false,
    val failed: Boolean = false,
    val stoppedByUser: Boolean = false,
)

/** Records the lifecycle around [ServerBootstrap] so the tray and the window see the same thing. */
internal class ServerController(
    private val bootstrap: ServerBootstrap,
) : AutoCloseable {
    private val starts = AtomicInteger()

    @Volatile private var failed = false

    @Volatile private var stoppedByUser = false

    fun ensureRunning(onStatus: (String) -> Unit = {}) {
        stoppedByUser = false
        failed = false
        starts.incrementAndGet()
        try {
            runCatching { bootstrap.ensureRunning(onStatus) }
                .onFailure { if (!stoppedByUser) failed = true }
                .getOrThrow()
        } finally {
            starts.decrementAndGet()
        }
    }

    fun stop() {
        stoppedByUser = true
        failed = false
        bootstrap.stop()
    }

    fun restart() {
        stop()
        ensureRunning()
    }

    fun view() = ProcessView(starts.get() > 0, bootstrap.isOwned, failed || bootstrap.hasCrashed, stoppedByUser)

    override fun close() {
        stoppedByUser = true
        bootstrap.close()
    }
}
