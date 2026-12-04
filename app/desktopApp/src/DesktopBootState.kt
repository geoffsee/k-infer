package org.gsio.kkt

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

internal enum class BootPhase { StartingServer, WaitingModel, Failed }

internal class DesktopBootState {
    var phase by mutableStateOf(BootPhase.StartingServer)
    var status by mutableStateOf("Starting chat server…")
    var error by mutableStateOf<String?>(null)
    var generation by mutableStateOf(0)

    // Bootstrap can fail through filesystem, process launch or HTTP errors.
    @Suppress("TooGenericExceptionCaught")
    suspend fun start(ensureRunning: ((String) -> Unit) -> Unit) {
        phase = BootPhase.StartingServer
        error = null
        status = "Starting chat server…"
        try {
            withContext(Dispatchers.IO) {
                ensureRunning { status = it }
            }
            phase = BootPhase.WaitingModel
        } catch (t: Throwable) {
            val (msg, hint) = ConnectionHints.forThrowable(t)
            error = "$msg\n$hint"
            phase = BootPhase.Failed
        }
    }
}
