package org.gsio.kkt.server

import io.ktor.client.request.delete
import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.client.request.options
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.server.testing.testApplication
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.runtime.Meter
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ManagementRoutesTest {
    @Test
    fun defaultModuleStartsEchoRuntime() =
        testApplication {
            application { module() }
            val health = client.get("/health")
            assertEquals(HttpStatusCode.OK, health.status)
            assertEquals("echo", health.field("mode"))
        }

    @Test
    fun settingsUpdatesKeysAndClearsThemWithoutCallingCloud() =
        testApplication {
            application { module(echoRuntime()) }
            val update =
                client.post("/settings") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"openAiApiKey":"test-openai","groqApiKey":"test-groq","preferredBackend":"echo"}""")
                }
            assertEquals(HttpStatusCode.OK, update.status)
            assertEquals("true", update.field("hasOpenAiKey"))
            assertEquals("true", update.field("hasGroqKey"))
            assertEquals("echo", update.field("preferredBackend"))
            val health = client.get("/health")
            assertEquals("true", health.field("hasOpenAiKey"))
            assertFalse(health.bodyAsText().contains("test-openai"))
            val clear =
                client.post("/settings") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"clearOpenAiKey":true,"clearGroqKey":true}""")
                }
            assertEquals("false", clear.field("hasOpenAiKey"))
            assertEquals("false", clear.field("hasGroqKey"))
        }

    @Test
    fun changingEchoModelSettingsPublishesSkippedLoad() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                client.post("/settings") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"modelName":"test-model","modelVersion":"v1","preferredBackend":"echo"}""")
                }
            assertEquals(HttpStatusCode.OK, response.status)
            assertEquals("test-model", response.field("selectedModel"))
            assertEquals("v1", response.field("modelVersion"))
            assertTrue(response.field("message").contains("unloaded"))
            val stream = client.get("/model/load/stream")
            assertEquals(HttpStatusCode.OK, stream.status)
            assertEquals("skipped", stream.field("state"))
        }

    @Test
    fun malformedAppJsonKeepsBadRequestStatus() =
        testApplication {
            application { module(echoRuntime()) }
            for (path in listOf("/settings", "/chat", "/chat/stream")) {
                val response =
                    client.post(path) {
                        contentType(ContentType.Application.Json)
                        setBody("{")
                    }
                assertEquals(HttpStatusCode.BadRequest, response.status, path)
            }
        }

    @Test
    fun sessionClearReportsWhetherHistoryExistedAndStopAlwaysAcknowledges() =
        testApplication {
            application { module(echoRuntime()) }
            val missing = client.delete("/sessions/demo")
            assertEquals(HttpStatusCode.OK, missing.status)
            assertEquals("false", missing.field("cleared"))
            val chat =
                client.post("/chat") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"sessionId":"demo","message":"hello"}""")
                }
            assertEquals(HttpStatusCode.OK, chat.status)
            val stop = client.post("/sessions/demo/stop")
            assertEquals(HttpStatusCode.OK, stop.status)
            assertEquals("true", stop.field("stopped"))
            assertEquals("demo", stop.field("sessionId"))
            val clear = client.delete("/sessions/demo")
            assertEquals("true", clear.field("cleared"))
            assertEquals("demo", clear.field("sessionId"))
            assertEquals("false", client.delete("/sessions/demo").field("cleared"))
        }

    @Test
    fun blankStreamMessageUsesStructuredError() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                client.post("/chat/stream") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"sessionId":"demo","message":" "}""")
                }
            assertEquals(HttpStatusCode.BadRequest, response.status)
            assertEquals("error", response.field("type"))
            assertEquals("Message must not be blank.", response.field("message"))
        }

    @Test
    fun chatStreamEmitsOrderedStatusTokensAndDone() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                client.post("/chat/stream") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"sessionId":"demo","message":"hello streaming world"}""")
                }
            assertEquals(HttpStatusCode.OK, response.status)
            assertEquals(ContentType.Application.Json, response.contentType()?.withoutParameters())
            val events =
                response
                    .bodyAsText()
                    .lineSequence()
                    .filter(String::isNotBlank)
                    .map { Json.parseToJsonElement(it).jsonObject }
                    .toList()
            assertEquals(
                "status",
                events
                    .first()
                    .getValue("type")
                    .jsonPrimitive.content,
            )
            assertEquals(
                "done",
                events
                    .last()
                    .getValue("type")
                    .jsonPrimitive.content,
            )
            val text =
                events
                    .filter { it.getValue("type").jsonPrimitive.content == "token" }
                    .joinToString("") { it.getValue("text").jsonPrimitive.content }
            assertEquals("(echo) You said: hello streaming world", text)
            assertEquals("true", client.delete("/sessions/demo").field("cleared"))
        }

    @Test
    fun backendFailureIsTranslatedToAppBadRequest() =
        testApplication {
            application { module(echoRuntime(Meter { error("test meter failure") })) }
            val response =
                client.post("/chat") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"sessionId":"demo","message":"hello"}""")
                }
            assertEquals(HttpStatusCode.BadRequest, response.status)
            assertTrue(response.field("reply").isNotBlank())
        }

    @Test
    fun corsAllowsAnyOriginButKeepsDefaultPreflightMethodRestrictions() =
        testApplication {
            application { module(echoRuntime()) }
            val origin = "https://example.test"
            val health = client.get("/health") { header(HttpHeaders.Origin, origin) }
            assertEquals(HttpStatusCode.OK, health.status)
            assertEquals("*", health.headers[HttpHeaders.AccessControlAllowOrigin])
            val preflight =
                client.options("/chat") {
                    header(HttpHeaders.Origin, origin)
                    header(HttpHeaders.AccessControlRequestMethod, "POST")
                }
            assertEquals(HttpStatusCode.OK, preflight.status)
            assertEquals("*", preflight.headers[HttpHeaders.AccessControlAllowOrigin])
            val denied =
                client.options("/sessions/demo") {
                    header(HttpHeaders.Origin, origin)
                    header(HttpHeaders.AccessControlRequestMethod, "DELETE")
                }
            assertEquals(HttpStatusCode.Forbidden, denied.status)
        }

    @Test
    fun explicitShutdownCallbackRunsWhenApplicationStops() {
        val runtime = echoRuntime()
        var closed = false
        testApplication {
            application {
                module(runtime.chat, onClose = {
                    closed = true
                    runtime.close()
                })
            }
            assertEquals(HttpStatusCode.OK, client.get("/health").status)
            assertFalse(closed)
        }
        assertTrue(closed)
    }

    private suspend fun HttpResponse.field(name: String): String =
        Json
            .parseToJsonElement(bodyAsText())
            .jsonObject
            .getValue(name)
            .jsonPrimitive.content
}
