package org.gsio.kkt

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.delay

internal enum class GatePhase { WaitingServer, LoadingModel, Ready, Failed }

internal class ModelGateState(
    private val chatClient: ChatClient,
    private val allowContinueOnFailure: Boolean,
    private val maxAttempts: Int = 180,
    private val retryDelayMs: Long = 500,
) {
    var phase by mutableStateOf(GatePhase.WaitingServer)
    var progress by mutableStateOf<ModelLoadProgress?>(null)
    var error by mutableStateOf<String?>(null)
    var generation by mutableStateOf(0)

    suspend fun load() {
        phase = GatePhase.WaitingServer
        progress = null
        error = null
        val initial = awaitHealth()
        if (initial == null) {
            phase = GatePhase.Failed
            return
        }
        error = null
        val load = initial.modelLoad
        progress = load
        if (load?.state != "loading") {
            // The initial cancelled state has always allowed the client to proceed.
            phase = terminalPhase(load?.state, streamed = false)
            return
        }
        phase = GatePhase.LoadingModel
        chatClient.modelLoadStream().collect { update ->
            progress = update
            if (update.state != "loading") phase = terminalPhase(update.state, streamed = true)
        }
        if (phase == GatePhase.LoadingModel) phase = GatePhase.Ready
    }

    // Retry all transport/decoding failures, as the original connection gate did.
    @Suppress("TooGenericExceptionCaught")
    private suspend fun awaitHealth(): ServerHealthResponse? {
        var health: ServerHealthResponse? = null
        var attempts = 0
        while (health == null && attempts < maxAttempts) {
            try {
                health = chatClient.health()
            } catch (t: Throwable) {
                error = ConnectionHints.forThrowable(t, chatClient.baseUrl).let { (m, h) -> "$m\n$h" }
                delay(retryDelayMs)
            }
            attempts++
        }
        return health
    }

    private fun terminalPhase(
        state: String?,
        streamed: Boolean,
    ): GatePhase {
        val failed = state == "failed" || (streamed && state == "cancelled")
        return if (failed && !allowContinueOnFailure) GatePhase.Failed else GatePhase.Ready
    }
}
