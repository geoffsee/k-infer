package org.gsio.kkt.join

import io.ktor.client.HttpClient
import io.ktor.client.plugins.timeout
import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsText
import io.ktor.http.isSuccess
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import org.slf4j.LoggerFactory

private const val REPORT_TIMEOUT_MILLIS = 30_000L
private const val MILLIS_PER_SECOND = 1000L

/** Accepts both the edge `/health` shape and k-infer's (`serverReady`, `modelName`, `modelReady`). */
@Serializable
private data class LocalHealth(
    val ok: Boolean? = null,
    @SerialName("uptime_secs") val uptimeSeconds: Long? = null,
    @SerialName("loaded_model_id") val loadedModelId: String? = null,
    @SerialName("stale_time_secs") val staleTimeSeconds: Long? = null,
    @SerialName("idle_secs") val idleSeconds: Long? = null,
    @SerialName("stale_remaining_secs") val staleRemainingSeconds: Long? = null,
    val serverReady: Boolean? = null,
    val modelName: String? = null,
    val modelReady: Boolean? = null,
) {
    val healthy: Boolean get() = ok != false && serverReady != false
    val loaded: String? get() = (loadedModelId ?: modelName.takeIf { modelReady == true })?.takeIf { it.isNotEmpty() }
}

@Serializable
private data class LocalModel(
    val id: String,
    val kind: String? = null,
    val status: String? = null,
    val capability: String? = null,
    @SerialName("owned_by") val ownedBy: String? = null,
) {
    // k-infer lists bucket entries it cannot load and an echo placeholder; neither should be routed to.
    val servable: Boolean
        get() = id.isNotEmpty() && capability !in setOf("unknown", "snapshot") && !(id == "echo" && ownedBy == "k-infer")

    val catalogKind: String? get() = kind ?: if (capability == "embed") "embedding" else capability
}

@Serializable
private data class LocalModels(
    val data: List<LocalModel> = emptyList(),
)

/** Builds the host and model reports from the local server's `/health` and `/v1/models`. */
internal class StatusReporter(
    private val http: HttpClient,
    private val options: JoinOptions,
) {
    private val log = LoggerFactory.getLogger(StatusReporter::class.java)
    private val startedMillis = System.currentTimeMillis()
    private val proxyMode = options.upstreamUserId != null
    private var loadedModel: String? = null

    suspend fun reports(): List<ControlMessage> = listOfNotNull(hostReport(), modelsReport())

    private suspend fun hostReport(): ControlMessage.HostReport {
        val uptime = (System.currentTimeMillis() - startedMillis) / MILLIS_PER_SECOND
        val response = attempt { fetch("/health") }.getOrNull()
        loadedModel = null
        if (response == null || !response.status.isSuccess()) {
            // An AI gateway upstream has no /health, so judge it by catalog reachability.
            val reachable = attempt { fetch("/v1/models").status.isSuccess() }.getOrDefault(false)
            return ControlMessage.HostReport(health = if (reachable) "ok" else "degraded", uptimeSeconds = uptime)
        }
        return attempt { protocolJson.decodeFromString<LocalHealth>(response.bodyAsText()) }
            .map { health ->
                loadedModel = health.loaded
                ControlMessage.HostReport(
                    health = if (health.healthy) "ok" else "degraded",
                    uptimeSeconds = health.uptimeSeconds ?: uptime,
                    staleTimeSeconds = health.staleTimeSeconds,
                    idleSeconds = health.idleSeconds,
                    staleRemainingSeconds = health.staleRemainingSeconds,
                    loadedModels = listOfNotNull(health.loaded),
                )
            }.getOrElse {
                log.warn("host report parse error")
                ControlMessage.HostReport(health = "degraded", uptimeSeconds = uptime)
            }
    }

    private suspend fun modelsReport(): ControlMessage.ModelsReport? =
        attempt {
            val response = fetch("/v1/models")
            check(response.status.isSuccess()) { "HTTP ${response.status.value}" }
            val models = protocolJson.decodeFromString<LocalModels>(response.bodyAsText()).data
            ControlMessage.ModelsReport(models.filter { it.servable }.map(::describe))
        }.onFailure { log.warn("models report failed: {}", it.message) }.getOrNull()

    // A proxied upstream owns residency, so its entries default to "loaded" to stay warm in routing.
    private fun describe(model: LocalModel): ModelInfo {
        val residency = if (proxyMode || model.id == loadedModel) "loaded" else "available"
        return ModelInfo(id = model.id, kind = model.catalogKind, status = model.status ?: residency)
    }

    private suspend fun fetch(path: String): HttpResponse =
        http.get("${options.localBase.trimEnd('/')}$path") {
            timeout { requestTimeoutMillis = REPORT_TIMEOUT_MILLIS }
            options.upstreamUserId?.let { header("x-user-id", it) }
        }
}
