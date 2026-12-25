package org.gsio.kkt.join

import io.ktor.client.HttpClient
import io.ktor.client.request.header
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.URLBuilder
import io.ktor.http.content.TextContent
import io.ktor.http.encodedPath
import io.ktor.http.isSuccess
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.slf4j.LoggerFactory
import java.io.IOException

private const val SESSION_PREFIX = "ejs_"
private const val ERROR_BODY_LIMIT = 200
internal const val SESSION_REFRESH_SKEW_MILLIS = 5 * 60 * 1000L

/** Minting a tunnel session failed; a 401 means the bootstrap token itself is dead. */
class CredentialsException(
    message: String,
    val status: Int? = null,
) : IOException(message) {
    val bootstrapRejected: Boolean get() = status == HttpStatusCode.Unauthorized.value
}

@Serializable
private data class CredentialsResponse(
    val token: String? = null,
    @SerialName("expires_at") val expiresAt: Long? = null,
    @SerialName("instance_id") val instanceId: String? = null,
)

private data class Session(
    val token: String,
    val expiresAt: Long,
)

/** HTTPS origin (plus any path prefix) of the gateway, from a `ws`/`wss`/`http`/`https` URL. */
internal fun httpGatewayBase(gatewayUrl: String): String =
    gatewayUrl
        .replaceFirst("wss://", "https://", ignoreCase = true)
        .replaceFirst("ws://", "http://", ignoreCase = true)
        .trimEnd('/')
        .removeSuffix("/join")

/** WebSocket tunnel URL: the gateway URL with a `/join` path and identity query parameters. */
internal fun joinUrl(
    gatewayUrl: String,
    instanceId: String,
    name: String?,
): String {
    val builder =
        URLBuilder(
            gatewayUrl
                .replaceFirst("https://", "wss://", ignoreCase = true)
                .replaceFirst("http://", "ws://", ignoreCase = true),
        )
    val path = builder.encodedPath.trimEnd('/')
    builder.encodedPath = if (path.endsWith("/join")) path else "$path/join"
    builder.parameters.append("instance_id", instanceId)
    name?.let { builder.parameters.append("name", it) }
    return builder.buildString()
}

/** Exchanges the long-lived bootstrap token for short-lived tunnel sessions, caching until near expiry. */
internal class GatewayCredentials(
    private val http: HttpClient,
    private val options: JoinOptions,
    private val instanceId: String,
    private val clock: () -> Long = System::currentTimeMillis,
) {
    private val log = LoggerFactory.getLogger(GatewayCredentials::class.java)
    private var session: Session? = null

    fun invalidate() {
        session = null
    }

    suspend fun sessionToken(): String {
        session?.takeIf { it.expiresAt - SESSION_REFRESH_SKEW_MILLIS > clock() }?.let { return it.token }
        return mint().also { session = it }.token
    }

    private suspend fun mint(): Session {
        val body =
            JsonObject(
                mapOf(
                    "instance_id" to JsonPrimitive(instanceId),
                    "name" to (options.name?.let(::JsonPrimitive) ?: JsonNull),
                ),
            )
        val response =
            http.post("${httpGatewayBase(options.gatewayUrl)}/join/credentials") {
                header(HttpHeaders.Authorization, "Bearer ${options.token}")
                options.name?.let { header("X-Instance-Name", it) }
                setBody(TextContent(body.toString(), ContentType.Application.Json))
            }
        val text = response.bodyAsText()
        if (!response.status.isSuccess()) {
            val status = response.status.value
            throw CredentialsException("credentials mint failed: HTTP $status ${text.take(ERROR_BODY_LIMIT)}", status)
        }
        return parse(text).also { log.info("minted tunnel session, expires_at={}", it.expiresAt) }
    }

    private fun parse(text: String): Session {
        // The payload holds a credential, so parse errors must not echo it.
        val payload =
            attempt { protocolJson.decodeFromString<CredentialsResponse>(text) }.getOrNull()
                ?: throw CredentialsException("credentials mint returned unexpected payload")
        val token = payload.token?.takeIf { it.startsWith(SESSION_PREFIX) }
        val expiresAt = payload.expiresAt
        val mismatched = payload.instanceId != null && payload.instanceId != instanceId
        if (token == null || expiresAt == null || mismatched) {
            val problem = if (mismatched) "gateway returned a different instance_id" else "credentials mint returned unexpected payload"
            throw CredentialsException(problem)
        }
        return Session(token, expiresAt)
    }
}
