package org.gsio.kkt.server

import io.ktor.http.HttpStatusCode
import io.ktor.server.application.ApplicationCall
import io.ktor.server.response.respond
import kotlinx.coroutines.CancellationException
import org.gsio.kkt.OpenAiErrorBody
import org.gsio.kkt.OpenAiErrorResponse
import org.gsio.kkt.runtime.OpenAiCompatException

internal suspend fun ApplicationCall.respondOpenAiErrors(
    fallbackMessage: String,
    action: suspend () -> Unit,
) {
    // This HTTP boundary deliberately converts any request/backend failure to the existing JSON error.
    @Suppress("TooGenericExceptionCaught")
    try {
        action()
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (error: OpenAiCompatException) {
        respond(HttpStatusCode.fromValue(error.status), OpenAiErrorResponse(error.body))
    } catch (error: Exception) {
        respond(
            HttpStatusCode.BadRequest,
            OpenAiErrorResponse(OpenAiErrorBody(error.message ?: fallbackMessage)),
        )
    }
}
