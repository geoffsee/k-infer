package org.gsio.kkt.server

import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.ApplicationCall
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.routing.Route
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import org.gsio.kkt.GatewayControlRequest
import org.gsio.kkt.GatewayControlResponse
import org.gsio.kkt.LOCAL_CONTROL_HEADER
import java.net.InetAddress

internal fun isLoopbackAddress(address: String): Boolean =
    runCatching { InetAddress.getByName(address).isLoopbackAddress }.getOrDefault(false)

/**
 * The server listens on every interface, so control is limited to same-machine callers that are not
 * browsers (no Origin) and not tunneled through the gateway (which strips the control header).
 */
private fun ApplicationCall.isLocalControl(isLocalAddress: (String) -> Boolean): Boolean =
    isLocalAddress(request.local.remoteAddress) &&
        request.headers[LOCAL_CONTROL_HEADER] != null &&
        request.headers[HttpHeaders.Origin] == null

internal fun Route.installGatewayRoutes(
    gateway: GatewayJoinController,
    isLocalAddress: (String) -> Boolean = ::isLoopbackAddress,
) {
    get("/gateway/status") {
        call.respond(gateway.snapshot())
    }
    post("/gateway/control") {
        suspend fun reply(
            status: HttpStatusCode,
            message: String,
        ) = call.respond(status, GatewayControlResponse(status == HttpStatusCode.OK, message, gateway.snapshot()))

        if (!call.isLocalControl(isLocalAddress)) {
            return@post reply(HttpStatusCode.Forbidden, "Gateway control is only available on this machine.")
        }
        val action = runCatching { call.receive<GatewayControlRequest>().action }.getOrNull()
        val command =
            when (action) {
                "pause" -> gateway::pause
                "resume" -> gateway::resume
                "reconnect" -> gateway::reconnect
                else -> return@post reply(HttpStatusCode.BadRequest, "action must be pause, resume or reconnect")
            }
        if (!gateway.enabled) return@post reply(HttpStatusCode.Conflict, "Gateway join is not configured.")
        command()
        reply(HttpStatusCode.OK, "$action accepted")
    }
}
