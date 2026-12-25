package org.gsio.kkt.join

import io.ktor.client.HttpClient
import io.ktor.client.request.header
import io.ktor.client.request.prepareRequest
import io.ktor.client.request.setBody
import io.ktor.client.request.url
import io.ktor.client.statement.bodyAsBytes
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.Url
import io.ktor.http.content.ByteArrayContent
import kotlinx.serialization.json.JsonObject
import java.net.URI
import java.util.Base64

private const val USER_ID_HEADER = "x-user-id"

// RFC 9110 hop-by-hop fields, plus Connection-nominated names collected at forward time.
private val hopByHopHeaders =
    setOf(
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    )

// Credentials never reach the upstream; length and framing headers are recomputed by the client.
internal val droppedRequestHeaders =
    setOf(
        "host",
        "authorization",
        "cookie",
        "x-api-key",
        "x-join-token",
        // Marks a same-machine control request; a tunneled caller must never be able to set it.
        "x-k-infer-local-control",
        USER_ID_HEADER,
        "content-type",
        "content-length",
    ) + hopByHopHeaders
private val droppedResponseHeaders = setOf("set-cookie") + hopByHopHeaders

/** Fixed hop-by-hop names plus every header named by a `Connection` value. */
internal fun connectionNominatedHeaders(headers: List<Pair<String, String>>): Set<String> =
    hopByHopHeaders +
        headers
            .asSequence()
            .filter { it.first.equals(HttpHeaders.Connection, ignoreCase = true) }
            .flatMap { it.second.split(',') }
            .map { it.trim().lowercase() }
            .filter { it.isNotEmpty() }
            .toSet()

/** One `http_request` tunnel message. */
internal data class TunnelRequest(
    val id: String,
    val method: String,
    val path: String,
    val headers: List<Pair<String, String>>,
    val bodyBase64: String?,
) {
    companion object {
        fun from(message: JsonObject): TunnelRequest? {
            val id = message.string("id") ?: return null
            return TunnelRequest(
                id = id,
                method = message.string("method") ?: "GET",
                path = message.string("path") ?: "/",
                headers = message.headerPairs("headers"),
                bodyBase64 = message.string("bodyBase64"),
            )
        }
    }
}

/**
 * In proxy mode the upstream only serves `/v1`, so the gateway's legacy `/ai` prefix is removed.
 */
internal fun rewriteUpstreamPath(
    path: String,
    proxyMode: Boolean,
): String {
    val absolute = if (path.startsWith("/")) path else "/$path"
    val legacy = absolute == "/ai/v1" || absolute.startsWith("/ai/v1/")
    return if (proxyMode && legacy) absolute.removePrefix("/ai") else absolute
}

/** Joins [path] to the origin of [localBase], refusing anything that would leave that origin. */
internal fun resolveLocalTarget(
    localBase: String,
    path: String,
): String {
    require(path.startsWith("/") && !path.startsWith("//")) { "invalid upstream path" }
    val base = URI(if ("://" in localBase) localBase else "http://$localBase")
    require(base.scheme != null && base.host != null) { "invalid LOCAL_BASE" }
    val port = if (base.port >= 0) ":${base.port}" else ""
    val origin = "${base.scheme}://${base.host}$port"
    val target = Url("$origin$path")
    val expected = Url(origin)
    require(target.host == expected.host && target.port == expected.port && target.protocol == expected.protocol) {
        "refusing to proxy outside LOCAL_BASE"
    }
    return "$origin$path"
}

internal class UpstreamProxy(
    private val http: HttpClient,
    private val options: JoinOptions,
) {
    /** Performs the tunneled request. The whole body, SSE included, is returned in one frame. */
    suspend fun forward(request: TunnelRequest): ControlMessage =
        attempt { execute(request) }.getOrElse { failure ->
            ControlMessage.Error(message = failure.message ?: failure.javaClass.simpleName, id = request.id)
        }

    private suspend fun execute(request: TunnelRequest): ControlMessage {
        val path = rewriteUpstreamPath(request.path, options.upstreamUserId != null)
        val target = resolveLocalTarget(options.localBase, path)
        val requestMethod = attempt { HttpMethod.parse(request.method) }.getOrDefault(HttpMethod.Get)
        // Parse Connection nominations from the client before injecting x-user-id.
        val requestDrop = droppedRequestHeaders + connectionNominatedHeaders(request.headers)
        val statement =
            http.prepareRequest {
                url(target)
                method = requestMethod
                request.headers
                    .filterNot { (name, _) -> name.lowercase() in requestDrop }
                    .forEach { (name, value) -> header(name, value) }
                options.upstreamUserId?.let { header(USER_ID_HEADER, it) }
                body(request, requestMethod)?.let { setBody(it) }
            }
        return statement.execute { response ->
            val bytes = response.bodyAsBytes()
            val responsePairs =
                response.headers.entries().flatMap { (name, values) -> values.map { name to it } }
            val responseDrop = droppedResponseHeaders + connectionNominatedHeaders(responsePairs)
            ControlMessage.HttpResponse(
                id = request.id,
                status = response.status.value,
                headers =
                    responsePairs
                        .filterNot { (name, _) -> name.lowercase() in responseDrop }
                        .map { (name, value) -> listOf(name.lowercase(), value) },
                bodyBase64 = bytes.takeIf { it.isNotEmpty() }?.let(Base64.getEncoder()::encodeToString),
            )
        }
    }

    private fun body(
        request: TunnelRequest,
        method: HttpMethod,
    ): ByteArrayContent? {
        val encoded = request.bodyBase64
        if (encoded == null || method == HttpMethod.Get || method == HttpMethod.Head) return null
        val contentType =
            request.headers
                .firstOrNull { it.first.equals(HttpHeaders.ContentType, ignoreCase = true) }
                ?.let { attempt { ContentType.parse(it.second) }.getOrNull() }
        return attempt { Base64.getDecoder().decode(encoded) }.getOrNull()?.let { ByteArrayContent(it, contentType) }
    }
}
