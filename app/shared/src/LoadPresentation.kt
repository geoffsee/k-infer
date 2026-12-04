package org.gsio.kkt

import kotlin.math.round

private const val BYTES_PER_UNIT = 1024
private const val DECIMAL_PRECISION = 10.0
private const val MILLIS_PER_SECOND = 1000.0
private const val SECONDS_PER_MINUTE = 60

internal fun buildLoadMeta(progress: ModelLoadProgress?): String {
    if (progress == null) return ""
    return buildString {
        progress.percent?.let { append("$it%") }
        val bytes = formatBytePair(progress.bytesLoaded, progress.totalBytes)
        if (bytes != null) {
            if (isNotEmpty()) append("  ")
            append(bytes)
        }
        progress.etaMs?.let { eta ->
            if (isNotEmpty()) append("  ")
            append("ETA ").append(formatEta(eta))
        }
        progress.lastLoadMs?.takeIf { progress.state == "ready" }?.let { ms ->
            if (isNotEmpty()) append("  ")
            append("last load ${ms}ms")
        }
    }
}

internal fun formatBytePair(
    loaded: Long?,
    total: Long?,
): String? {
    if (total == null || total <= 0L) return null
    val loadedLabel = formatBytes(loaded ?: 0L)
    return "$loadedLabel / ${formatBytes(total)}"
}

internal fun formatBytes(bytes: Long): String {
    if (bytes < BYTES_PER_UNIT) return "$bytes B"
    val units = arrayOf("KB", "MB", "GB", "TB")
    var value = bytes.toDouble()
    var unit = -1
    while (value >= BYTES_PER_UNIT && unit < units.lastIndex) {
        value /= BYTES_PER_UNIT.toDouble()
        unit++
    }
    val rounded = round(value * DECIMAL_PRECISION) / DECIMAL_PRECISION
    return "$rounded ${units[unit]}"
}

internal fun formatEta(etaMs: Long): String {
    val seconds = (etaMs / MILLIS_PER_SECOND).coerceAtLeast(0.0)
    return if (seconds < SECONDS_PER_MINUTE) {
        "${round(seconds).toInt()}s"
    } else {
        val minutes = (seconds / SECONDS_PER_MINUTE.toDouble())
        val rounded = round(minutes * DECIMAL_PRECISION) / DECIMAL_PRECISION
        "${rounded}m"
    }
}
