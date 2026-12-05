package org.gsio.kinfer.devtools

import kotlinx.serialization.json.JsonObject
import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.time.Duration

internal class E2eHttp(
    private val endpoint: String,
) {
    private val client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(CONNECT_SECONDS)).build()

    fun get(path: String): JsonObject = request(path, null)

    fun post(
        path: String,
        body: String,
    ): JsonObject = request(path, body)

    private fun request(
        path: String,
        body: String?,
    ): JsonObject {
        val builder = HttpRequest.newBuilder(URI("$endpoint$path")).timeout(Duration.ofSeconds(REQUEST_SECONDS))
        if (body != null) builder.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body))
        val response = client.send(builder.build(), HttpResponse.BodyHandlers.ofString())
        check(response.statusCode() in HTTP_SUCCESS) { "HTTP ${response.statusCode()} for $path" }
        return decodeObject(response.body())
    }

    fun available(): Boolean =
        try {
            get("/health")
            true
        } catch (_: IOException) {
            false
        }

    private companion object {
        const val CONNECT_SECONDS = 2L
        const val REQUEST_SECONDS = 10L
        val HTTP_SUCCESS = 200..299
    }
}

internal fun awaitCondition(
    seconds: Long,
    description: String,
    condition: () -> Boolean,
) {
    val deadline = System.nanoTime() + Duration.ofSeconds(seconds).toNanos()
    while (System.nanoTime() < deadline) {
        if (condition()) return
        Thread.sleep(POLL_MILLIS)
    }
    error("Timed out waiting for $description")
}

private const val POLL_MILLIS = 250L
