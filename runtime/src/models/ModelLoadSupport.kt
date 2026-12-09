package org.gsio.kkt.runtime

import org.gsio.kkt.ModelLoadProgress
import org.gsio.kkt.ModelLoadStage
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.ConcurrentHashMap

private const val BYTES_PER_UNIT = 1024
private const val DECIMAL_PRECISION = 10.0
private const val COMPLETE_PERCENT = 100

data class TritonLoadUpdate(
    val stage: String,
    val message: String,
    val percent: Int,
    val totalBytes: Long? = null,
    val bytesLoaded: Long? = null,
    val etaMs: Long? = null,
)

fun interface TritonLoadProgress {
    fun onProgress(update: TritonLoadUpdate)
}

object ModelWeightInventory {
    data class Inventory(
        val totalBytes: Long,
        val files: Map<String, Long>,
    )

    fun scan(
        modelRepo: Path,
        modelName: String,
    ): Inventory {
        val versionDir = modelRepo.resolve(modelName).resolve("1")
        if (!Files.isDirectory(versionDir)) {
            return Inventory(0L, emptyMap())
        }
        val files = ConcurrentHashMap<String, Long>()
        Files.list(versionDir).use { stream ->
            stream.filter { Files.isRegularFile(it) }.forEach { path ->
                val name = path.fileName.toString()
                val lower = name.lowercase()
                val metadata = lower in setOf("tokenizer.json", "config.json")
                val artifact = listOf(".safetensors", ".index.json", ".gguf").any(lower::endsWith)
                if (metadata || artifact) {
                    files[name] = Files.size(path)
                }
            }
        }
        return Inventory(totalBytes = files.values.sum(), files = files.toMap())
    }

    fun formatBytes(bytes: Long): String {
        if (bytes < BYTES_PER_UNIT) return "$bytes B"
        val units = arrayOf("KB", "MB", "GB", "TB")
        var value = bytes.toDouble()
        var unit = -1
        while (value >= BYTES_PER_UNIT && unit < units.lastIndex) {
            value /= BYTES_PER_UNIT.toDouble()
            unit++
        }
        val rounded = kotlin.math.round(value * DECIMAL_PRECISION) / DECIMAL_PRECISION
        return "$rounded ${units[unit]}"
    }
}

/**
 * Tracks checklist stages and publishes [ModelLoadProgress] snapshots.
 */
class ModelLoadProgressBuilder(
    private val modelName: String? = null,
) {
    private val stageOrder =
        listOf(
            "resolve" to "Resolve repository",
            "jni" to "Load native bindings",
            "options" to "Configure Triton",
            "server" to "Load weights",
            "model_ready" to "Check readiness",
            "warmup" to "Warm up inference",
            "done" to "Ready",
        )

    private val stages =
        stageOrder
            .map { (id, label) ->
                ModelLoadStage(id = id, label = label, state = "pending")
            }.toMutableList()

    private val stageStartedAt = ConcurrentHashMap<String, Long>()
    private val loadStartedAt = System.currentTimeMillis()

    var totalBytes: Long? = null
    var bytesLoaded: Long? = null
    var etaMs: Long? = null
    var percent: Int = 0
    var message: String = "Starting…"
    var stage: String = "resolve"
    var error: String? = null

    fun applyUpdate(update: TritonLoadUpdate): ModelLoadProgress {
        activate(update.stage)
        stage = update.stage
        message = update.message
        percent = update.percent.coerceIn(0, COMPLETE_PERCENT)
        update.totalBytes?.let { totalBytes = it }
        update.bytesLoaded?.let { bytesLoaded = it }
        etaMs = update.etaMs ?: estimateEta()
        return snapshot(state = "loading")
    }

    fun snapshot(
        state: String,
        overrideMessage: String? = null,
        lastLoadMs: Long? = null,
    ): ModelLoadProgress {
        if (state == "ready") {
            markDone("done")
            stage = "done"
            percent = COMPLETE_PERCENT
        }
        if (state == "failed" || state == "cancelled") {
            markFailed(stage)
        }
        if (state == "skipped") {
            stages.replaceAll { it.copy(state = "skipped", durationMs = it.durationMs) }
        }
        return ModelLoadProgress(
            state = state,
            stage = stage,
            message = overrideMessage ?: message,
            percent = percent,
            modelName = modelName,
            error = error,
            totalBytes = totalBytes,
            bytesLoaded = bytesLoaded,
            etaMs = if (state == "loading") etaMs else null,
            stages = stages.toList(),
            lastLoadMs =
                lastLoadMs ?: if (state == "ready") {
                    System.currentTimeMillis() - loadStartedAt
                } else {
                    null
                },
        )
    }

    fun elapsedMs(): Long = System.currentTimeMillis() - loadStartedAt

    private fun activate(stageId: String) {
        val idx = stages.indexOfFirst { it.id == stageId }
        if (idx < 0) return
        for (i in 0 until idx) {
            val current = stages[i]
            if (current.state == "pending" || current.state == "active") {
                val started = stageStartedAt[current.id]
                val duration = started?.let { System.currentTimeMillis() - it }
                stages[i] = current.copy(state = "done", durationMs = duration ?: current.durationMs)
            }
        }
        val active = stages[idx]
        if (active.state != "active") {
            stageStartedAt[stageId] = System.currentTimeMillis()
            stages[idx] = active.copy(state = "active")
        }
    }

    private fun markDone(stageId: String) {
        activate(stageId)
        val idx = stages.indexOfFirst { it.id == stageId }
        if (idx < 0) return
        val started = stageStartedAt[stageId]
        stages[idx] =
            stages[idx].copy(
                state = "done",
                durationMs = started?.let { System.currentTimeMillis() - it },
            )
        for (i in idx + 1 until stages.size) {
            if (stages[i].state == "pending") {
                stages[i] = stages[i].copy(state = "skipped")
            }
        }
    }

    private fun markFailed(stageId: String) {
        val idx =
            stages.indexOfFirst { it.id == stageId }.takeIf { it >= 0 }
                ?: stages.indexOfFirst { it.state == "active" }.takeIf { it >= 0 }
                ?: return
        val started = stageStartedAt[stages[idx].id]
        stages[idx] =
            stages[idx].copy(
                state = "failed",
                durationMs = started?.let { System.currentTimeMillis() - it },
            )
    }

    private fun estimateEta(): Long? {
        val total = totalBytes ?: 0L
        val loaded = bytesLoaded ?: 0L
        if (loaded <= 0L || loaded >= total) return null
        val elapsed = elapsedMs().coerceAtLeast(1L)
        val rate = loaded.toDouble() / elapsed
        return if (rate > 0.0) ((total - loaded) / rate).toLong().coerceAtLeast(0L) else null
    }
}
