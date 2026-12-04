package org.gsio.kkt.runtime

import java.io.OutputStream
import java.io.PrintStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

private const val TRACKER_RESIDUAL_INTERVAL_MS = 900L

private const val TRACKER_RESIDUAL_MAX_PERCENT = 85

private const val TRACKER_RESIDUAL_JOIN_MS = 500L

private const val TEE_LINE_LIMIT = 8_000

private const val TEE_BYTE_MASK = 0xFF

private const val TRACKER_NANOS_PER_MILLI = 1_000_000L

/**
 * During `TRITONSERVER_ServerNew`, tees stdout/stderr for weight-file mentions and keeps a slow
 * residual percent creep so the UI never looks frozen.
 */
internal class TritonServerLoadTracker(
    private val modelName: String,
    private val inventory: ModelWeightInventory.Inventory,
    private val loadingMessage: String,
    private val onProgress: (stage: String, message: String, percent: Int, bytesLoaded: Long?, etaMs: Long?) -> Unit,
) {
    private val done = AtomicBoolean(false)
    private val matched = ConcurrentHashMap.newKeySet<String>()
    private val loadedBytes = AtomicLong(0L)
    private val lastPercent = AtomicInteger(TRITON_PERCENT_WEIGHTS_START)
    private val startedAt = System.nanoTime()
    private var outTee: TeeStream? = null
    private var errTee: TeeStream? = null
    private var previousOut: PrintStream? = null
    private var previousErr: PrintStream? = null
    private var residualThread: Thread? = null

    fun start() {
        val priorOut = System.out
        val priorErr = System.err
        previousOut = priorOut
        previousErr = priorErr
        val out = TeeStream(priorOut) { onLogLine(it) }
        val err = TeeStream(priorErr) { onLogLine(it) }
        outTee = out
        errTee = err
        System.setOut(PrintStream(out, true))
        System.setErr(PrintStream(err, true))

        residualThread =
            Thread(::creepWhileLoading, "triton-load-residual").apply {
                isDaemon = true
                start()
            }
    }

    fun stop() {
        done.set(true)
        residualThread?.interrupt()
        runCatching { residualThread?.join(TRACKER_RESIDUAL_JOIN_MS) }
        previousOut?.let { System.setOut(it) }
        previousErr?.let { System.setErr(it) }
        outTee?.closeTee()
        errTee?.closeTee()
    }

    fun onLogLine(line: String) {
        if (line.isBlank() || recordWeightFiles(line)) return
        tritonLogLineProgress(line, modelName)?.let { (percent, detail) -> bumpTo(percent, detail) }
    }

    /** Credits every not-yet-seen weight file named by [line]; true when the line advanced loading. */
    private fun recordWeightFiles(line: String): Boolean {
        val lower = line.lowercase()
        val mentioned =
            inventory.files.filterKeys { name ->
                name !in matched && (line.contains(name) || lower.contains(name.lowercase()))
            }
        mentioned.forEach { (name, size) ->
            matched.add(name)
            val loaded = loadedBytes.addAndGet(size)
            val percent = tritonWeightPercent(loaded, inventory.totalBytes, lastPercent.get())
            lastPercent.updateAndGet { maxOf(it, percent) }
            publish(lastPercent.get(), loaded, detail = name)
        }
        return mentioned.isNotEmpty()
    }

    private fun bumpTo(
        target: Int,
        detail: String?,
    ) {
        val next = lastPercent.updateAndGet { maxOf(it, target.coerceAtMost(TRITON_PERCENT_WEIGHTS_MAX)) }
        publish(next, loadedBytes.get(), detail)
    }

    private fun creepWhileLoading() {
        while (!done.get() && sleepUninterrupted(TRACKER_RESIDUAL_INTERVAL_MS)) {
            creepOnce()
        }
    }

    private fun sleepUninterrupted(millis: Long): Boolean =
        try {
            Thread.sleep(millis)
            true
        } catch (_: InterruptedException) {
            false
        }

    /** Only creeps when the logs have not advanced the percent recently. */
    private fun creepOnce() {
        if (done.get()) return
        val current = lastPercent.get()
        if (current in TRITON_PERCENT_WEIGHTS_START until TRACKER_RESIDUAL_MAX_PERCENT) {
            val next = (current + 1).coerceAtMost(TRACKER_RESIDUAL_MAX_PERCENT)
            if (lastPercent.compareAndSet(current, next)) {
                publish(next, loadedBytes.get())
            }
        }
    }

    private fun publish(
        percent: Int,
        loaded: Long,
        detail: String? = null,
    ) {
        val total = inventory.totalBytes.takeIf { it > 0L }
        val eta = tritonLoadEtaMs(loaded, total, (System.nanoTime() - startedAt) / TRACKER_NANOS_PER_MILLI)
        onProgress(
            "server",
            tritonLoadMessage(loadingMessage, detail, loaded, total),
            percent,
            loaded.takeIf { total != null },
            eta,
        )
    }

    private class TeeStream(
        private val downstream: PrintStream,
        private val onLine: (String) -> Unit,
    ) : OutputStream() {
        private val buffer = StringBuilder()

        override fun write(b: Int) {
            downstream.write(b)
            handle(b.toChar())
        }

        override fun write(
            b: ByteArray,
            off: Int,
            len: Int,
        ) {
            downstream.write(b, off, len)
            for (i in off until off + len) {
                handle((b[i].toInt() and TEE_BYTE_MASK).toChar())
            }
        }

        private fun handle(ch: Char) {
            if (ch == '\n') {
                flushLine()
            } else if (ch != '\r') {
                buffer.append(ch)
                if (buffer.length > TEE_LINE_LIMIT) flushLine()
            }
        }

        fun closeTee() {
            if (buffer.isNotEmpty()) flushLine()
        }

        private fun flushLine() {
            val line = buffer.toString()
            buffer.setLength(0)
            onLine(line)
        }
    }
}
