package org.gsio.kkt

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.KSerializer
import kotlinx.serialization.json.Json
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.time.Duration

private const val HTTP_OK = 200
private val requestTimeout = Duration.ofSeconds(2)

internal interface ServiceProbe {
    /** Null when the server does not answer. */
    suspend fun health(): ServerHealthResponse?

    /** Null when the server does not answer or predates gateway status. */
    suspend fun gateway(): GatewayStatusResponse?

    /** True when the server accepted the pause, resume or reconnect. */
    suspend fun control(action: String): Boolean
}

internal class HttpServiceProbe(
    serverUrl: String,
) : ServiceProbe {
    private val base = serverUrl.trimEnd('/').removeSuffix("/v1")
    private val json = Json { ignoreUnknownKeys = true }
    private val http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(1)).build()

    override suspend fun health() = fetch("/health", ServerHealthResponse.serializer())

    override suspend fun gateway() = fetch("/gateway/status", GatewayStatusResponse.serializer())

    override suspend fun control(action: String): Boolean {
        val body = json.encodeToString(GatewayControlRequest.serializer(), GatewayControlRequest(action))
        val response =
            send("/gateway/control") {
                header("Content-Type", "application/json")
                header(LOCAL_CONTROL_HEADER, "1")
                POST(HttpRequest.BodyPublishers.ofString(body))
            }
        return response?.statusCode() == HTTP_OK
    }

    private suspend fun <T> fetch(
        path: String,
        serializer: KSerializer<T>,
    ): T? {
        val response = send(path) { GET() }?.takeIf { it.statusCode() == HTTP_OK } ?: return null
        return runCatching { json.decodeFromString(serializer, response.body()) }.getOrNull()
    }

    private suspend fun send(
        path: String,
        configure: HttpRequest.Builder.() -> Unit,
    ): HttpResponse<String>? =
        withContext(Dispatchers.IO) {
            runCatching {
                val request = HttpRequest.newBuilder(URI.create(base + path)).timeout(requestTimeout).apply(configure)
                http.send(request.build(), HttpResponse.BodyHandlers.ofString())
            }.getOrNull()
        }
}
