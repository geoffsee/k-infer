package org.gsio.kkt.join

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

enum class GatewayJoinState { DISABLED, CONNECTING, CONNECTED, RECONNECTING, STOPPED, FATAL }

/** Observable join state. [lastError] is a fixed category so it cannot leak addresses or tokens. */
data class GatewayJoinSnapshot(
    val state: GatewayJoinState = GatewayJoinState.STOPPED,
    val instanceName: String? = null,
    val reconnectAttempts: Int = 0,
    val lastConnectedAtMs: Long? = null,
    val lastError: String? = null,
)

/** Thread-safe transitions of one client's [GatewayJoinSnapshot]. */
internal class JoinStatusTracker(
    instanceName: String?,
    private val clock: () -> Long = System::currentTimeMillis,
) {
    private val mutable = MutableStateFlow(GatewayJoinSnapshot(instanceName = instanceName))
    val status: StateFlow<GatewayJoinSnapshot> = mutable.asStateFlow()

    fun connecting() =
        mutable.update {
            val next = if (it.reconnectAttempts == 0) GatewayJoinState.CONNECTING else GatewayJoinState.RECONNECTING
            it.copy(state = next)
        }

    fun connected() =
        mutable.update {
            it.copy(state = GatewayJoinState.CONNECTED, reconnectAttempts = 0, lastConnectedAtMs = clock(), lastError = null)
        }

    fun closed(code: Short?) = mutable.update { it.copy(lastError = code?.let { c -> "connection_closed_$c" } ?: "connection_closed") }

    fun retrying(failure: Throwable?) =
        mutable.update {
            it.copy(
                state = GatewayJoinState.RECONNECTING,
                reconnectAttempts = it.reconnectAttempts + 1,
                lastError = failure?.let(::errorCategory) ?: it.lastError,
            )
        }

    fun fatal(failure: Throwable) = mutable.update { it.copy(state = GatewayJoinState.FATAL, lastError = errorCategory(failure)) }

    fun stopped() =
        mutable.update {
            if (it.state == GatewayJoinState.FATAL) it else it.copy(state = GatewayJoinState.STOPPED)
        }
}

internal fun errorCategory(failure: Throwable): String =
    when (failure) {
        is CredentialsException -> if (failure.bootstrapRejected) "credentials_rejected" else "credentials_failed"
        is FatalCloseException -> "fatal_close_${failure.code}"
        is HandshakeTimeoutException -> "handshake_timeout"
        is IllegalArgumentException -> "invalid_config"
        else -> "connection_failed"
    }
