package org.gsio.kkt.runtime

import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

private const val TRITON_NANOS_PER_MILLI = 1_000_000.0

internal const val TRITON_PERCENT_MIN = 0

internal const val TRITON_PERCENT_MAX = 100

internal const val TRITON_PERCENT_RESOLVE_REPOSITORY = 4

internal const val TRITON_PERCENT_RESOLVE_MODEL = 6

internal const val TRITON_PERCENT_RESOLVE_INVENTORY = 7

internal const val TRITON_PERCENT_PROVISION = 8

internal const val TRITON_PERCENT_JNI = 12

internal const val TRITON_PERCENT_OPTIONS = 22

/** Weight loading owns 28..88; the server-new log tracker and the residual creep share that span. */
internal const val TRITON_PERCENT_WEIGHTS_START = 28

internal const val TRITON_PERCENT_WEIGHTS_SPAN = 60

internal const val TRITON_PERCENT_WEIGHTS_MAX = 88

internal const val TRITON_PERCENT_WEIGHTS_DONE = 90

internal const val TRITON_PERCENT_READINESS = 92

internal const val TRITON_PERCENT_WARMUP = 93

private const val TRITON_PERCENT_TOKENIZER = 45

private const val TRITON_PERCENT_BACKEND = 40

private const val TRITON_PERCENT_MODEL_LOADED = 80

private const val TRITON_PERCENT_MODEL_MENTION = 50

internal fun tritonElapsedMs(startedAtNanos: Long): Double = (System.nanoTime() - startedAtNanos) / TRITON_NANOS_PER_MILLI

/** Appends a human-readable total size and the trailing ellipsis shared by the load messages. */
internal fun tritonSizeAnnotatedMessage(
    base: String,
    totalBytes: Long,
): String =
    buildString {
        append(base)
        if (totalBytes > 0L) {
            append(" (")
            append(ModelWeightInventory.formatBytes(totalBytes))
            append(")")
        }
        append("…")
    }

internal fun tritonWeightPercent(
    loadedBytes: Long,
    totalBytes: Long,
    fallback: Int,
): Int {
    if (totalBytes <= 0L) return fallback
    val fraction = (loadedBytes.toDouble() / totalBytes.toDouble()).coerceIn(0.0, 1.0)
    return (TRITON_PERCENT_WEIGHTS_START + fraction * TRITON_PERCENT_WEIGHTS_SPAN)
        .toInt()
        .coerceIn(TRITON_PERCENT_WEIGHTS_START, TRITON_PERCENT_WEIGHTS_MAX)
}

/** Remaining time extrapolated from the observed byte rate, or null while that cannot be estimated. */
internal fun tritonLoadEtaMs(
    loadedBytes: Long,
    totalBytes: Long?,
    elapsedMs: Long,
): Long? {
    if (totalBytes == null || loadedBytes <= 0L || loadedBytes >= totalBytes) return null
    val rate = loadedBytes.toDouble() / elapsedMs.coerceAtLeast(1L)
    return if (rate > 0.0) ((totalBytes - loadedBytes) / rate).toLong() else null
}

/** Percent floor and progress detail implied by a Triton log line that mentions no weight file. */
internal fun tritonLogLineProgress(
    line: String,
    modelName: String,
): Pair<Int, String?>? {
    val lower = line.lowercase()
    return when {
        "tokenizer" in lower -> TRITON_PERCENT_TOKENIZER to "tokenizer"
        "backend" in lower && "metal" in lower -> TRITON_PERCENT_BACKEND to "Metal backend"
        "backend" in lower && "cuda" in lower -> TRITON_PERCENT_BACKEND to "CUDA backend"
        "successfully loaded" in lower || "model load" in lower -> TRITON_PERCENT_MODEL_LOADED to null
        modelName.lowercase() in lower && ("load" in lower || "model" in lower) -> TRITON_PERCENT_MODEL_MENTION to null
        else -> null
    }
}

internal fun tritonLoadMessage(
    base: String,
    detail: String?,
    loadedBytes: Long,
    totalBytes: Long?,
): String =
    buildString {
        append(base)
        if (detail != null) append("\n").append(detail)
        if (totalBytes != null) {
            append("\n")
            append(ModelWeightInventory.formatBytes(loadedBytes))
            append(" / ")
            append(ModelWeightInventory.formatBytes(totalBytes))
        }
    }

/** Repository locations searched in order when `TRITON_MODEL_REPOSITORY` is absent or blank. */
internal fun tritonRepositoryCandidates(explicitModelRepo: String?): List<Path> =
    listOfNotNull(
        explicitModelRepo?.takeIf { it.isNotBlank() }?.let { Path.of(it) },
        Path.of("models"),
        Path.of("../models"),
        Path.of(System.getProperty("user.dir"), "models"),
    ).map { it.toAbsolutePath().normalize() }

internal fun resolveTritonRepository(explicitModelRepo: String?): Path? =
    tritonRepositoryCandidates(explicitModelRepo).firstOrNull { Files.isDirectory(it) }

/** First model directory holding a `config.pbtxt`, mirroring how Triton itself discovers models. */
internal fun resolveTritonModelName(
    modelRepository: Path,
    requested: String?,
): String? =
    requested?.takeIf { it.isNotBlank() }
        ?: Files.list(modelRepository).use { stream ->
            stream
                .filter { Files.isDirectory(it) && Files.isRegularFile(it.resolve("config.pbtxt")) }
                .map { it.fileName.toString() }
                .sorted()
                .findFirst()
                .orElse(null)
        }

internal data class TritonModelSelection(
    val repository: Path,
    val modelName: String,
    val inventory: ModelWeightInventory.Inventory,
)

/**
 * Resolves the repository, model name and weight inventory to load, reporting every step through
 * [report] and returning null with the reason reported when no loadable model is present.
 */
internal fun selectTritonModel(
    explicitModelRepo: String?,
    requestedModelName: String?,
    report: (stage: String, message: String, percent: Int, totalBytes: Long?) -> Unit,
): TritonModelSelection? {
    report("resolve", "Resolving model repository…", TRITON_PERCENT_RESOLVE_REPOSITORY, null)
    val repository = resolveTritonRepository(explicitModelRepo)
    val modelName = repository?.let { resolveTritonModelName(it, requestedModelName) }
    val selection =
        if (repository != null && modelName != null && Files.isDirectory(repository.resolve(modelName))) {
            TritonModelSelection(repository, modelName, ModelWeightInventory.scan(repository, modelName))
        } else {
            null
        }
    if (selection == null) {
        val (message, percent) =
            when {
                repository == null -> {
                    "No model repository found." to TRITON_PERCENT_RESOLVE_REPOSITORY
                }

                modelName == null -> {
                    "No Triton model (config.pbtxt) found in repository." to TRITON_PERCENT_RESOLVE_MODEL
                }

                else -> {
                    "Model directory `$modelName` missing." to TRITON_PERCENT_RESOLVE_MODEL
                }
            }
        report("resolve", message, percent, null)
        return null
    }
    val totalBytes = selection.inventory.totalBytes.takeIf { it > 0L }
    report(
        "resolve",
        tritonSizeAnnotatedMessage("Found `${selection.modelName}`", selection.inventory.totalBytes),
        TRITON_PERCENT_RESOLVE_INVENTORY,
        totalBytes,
    )
    report(
        "resolve",
        "Locating local Triton backend for `${selection.modelName}`…",
        TRITON_PERCENT_PROVISION,
        totalBytes,
    )
    return selection
}

/**
 * Counts open leases on a closeable resource. Leases are shared: any number may be open at once.
 * Closing refuses new leases and blocks until the open ones are released.
 */
internal class LeaseGate {
    private val lock = ReentrantLock()
    private val released = lock.newCondition()
    private var open = 0
    private var closed = false

    val openLeases: Int get() = lock.withLock { open }
    val isClosing: Boolean get() = lock.withLock { closed }

    fun tryAcquire(): Lease? {
        lock.withLock {
            if (closed) return null
            open++
        }
        return Lease(this)
    }

    class Lease internal constructor(
        private val gate: LeaseGate,
    ) : AutoCloseable {
        private val done = AtomicBoolean(false)

        fun requireOwner(owner: LeaseGate) {
            check(gate === owner && !done.get()) { "A valid lease on the selected service is required" }
        }

        override fun close() {
            if (done.compareAndSet(false, true)) {
                gate.lock.withLock {
                    gate.open--
                    gate.released.signalAll()
                }
            }
        }
    }

    /** Runs [operation] under a lease, failing with [closedMessage] once closing has begun. */
    inline fun <T> withLease(
        closedMessage: String,
        operation: () -> T,
    ): T = (tryAcquire() ?: error(closedMessage)).use { operation() }

    /** Returns false when already closed; otherwise waits for open leases and returns true. */
    fun closeAndAwait(): Boolean =
        lock.withLock {
            if (closed) return false
            closed = true
            while (open > 0) released.awaitUninterruptibly()
            true
        }
}
