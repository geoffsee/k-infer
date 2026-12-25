package org.gsio.kkt.join

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

private const val PROTOCOL_VERSION = 1

internal val protocolJson =
    Json {
        encodeDefaults = true
        explicitNulls = false
        ignoreUnknownKeys = true
    }

/** Messages sent from this client to the gateway tunnel. */
@Serializable
internal sealed interface ControlMessage {
    @Serializable
    @SerialName("hello")
    data class Hello(
        val name: String? = null,
        val v: Int = PROTOCOL_VERSION,
    ) : ControlMessage

    @Serializable
    @SerialName("http_response")
    data class HttpResponse(
        val id: String,
        val status: Int,
        val headers: List<List<String>>,
        val bodyBase64: String? = null,
        val v: Int = PROTOCOL_VERSION,
    ) : ControlMessage

    @Serializable
    @SerialName("error")
    data class Error(
        val message: String,
        val id: String? = null,
        val v: Int = PROTOCOL_VERSION,
    ) : ControlMessage

    @Serializable
    @SerialName("models_report")
    data class ModelsReport(
        val models: List<ModelInfo>,
        val v: Int = PROTOCOL_VERSION,
    ) : ControlMessage

    @Serializable
    @SerialName("host_report")
    data class HostReport(
        val health: String,
        @SerialName("uptime_secs") val uptimeSeconds: Long,
        @SerialName("stale_time_secs") val staleTimeSeconds: Long? = null,
        @SerialName("idle_secs") val idleSeconds: Long? = null,
        @SerialName("stale_remaining_secs") val staleRemainingSeconds: Long? = null,
        @SerialName("loaded_models") val loadedModels: List<String> = emptyList(),
        val v: Int = PROTOCOL_VERSION,
    ) : ControlMessage
}

internal fun ControlMessage.encode(): String = protocolJson.encodeToString(ControlMessage.serializer(), this)

@Serializable
internal data class ModelInfo(
    val id: String,
    val kind: String? = null,
    val status: String? = null,
)
