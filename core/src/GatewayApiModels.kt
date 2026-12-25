package org.gsio.kkt

import kotlinx.serialization.Serializable

/** Header a local gateway control request must carry; the gateway tunnel never forwards it. */
const val LOCAL_CONTROL_HEADER = "X-K-Infer-Local-Control"

/** Safe gateway-join metadata. It never carries the gateway address or any token. */
@Serializable
data class GatewayStatusResponse(
    val enabled: Boolean = false,
    /** DISABLED | CONNECTING | CONNECTED | RECONNECTING | STOPPED | FATAL */
    val state: String = "DISABLED",
    val instanceName: String? = null,
    val reconnectAttempts: Int = 0,
    val lastConnectedAtMs: Long? = null,
    /** A fixed error category such as connection_failed, never an exception message. */
    val lastError: String? = null,
)

@Serializable
data class GatewayControlRequest(
    /** pause | resume | reconnect */
    val action: String,
)

@Serializable
data class GatewayControlResponse(
    val ok: Boolean,
    val message: String,
    val status: GatewayStatusResponse,
)
