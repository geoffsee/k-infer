package org.gsio.kkt.server

import io.ktor.client.request.get
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.server.testing.testApplication
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.OpenAiResponseObject
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ResponseStreamingTest {
    @Test
    fun streamingResponseEmitsCreatedDeltaCompletedAndStoresResult() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                client.post("/v1/responses") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"input":"hello streaming world","stream":true,"instructions":"be concise"}""")
                }
            assertEquals(HttpStatusCode.OK, response.status)
            assertEquals(ContentType.Text.EventStream, response.contentType()?.withoutParameters())
            val text = response.bodyAsText()
            assertTrue(text.indexOf("event: response.created") < text.indexOf("event: response.output_text.delta"))
            assertTrue(text.indexOf("event: response.output_text.delta") < text.indexOf("event: response.completed"))
            val completed = text.substringAfter("event: response.completed\ndata: ").substringBefore("\n\n")
            val result = Json.decodeFromString(OpenAiResponseObject.serializer(), completed)
            assertEquals("completed", result.status)
            val lookup = client.get("/v1/responses/${result.id}")
            assertEquals(HttpStatusCode.OK, lookup.status)
            assertEquals(result, Json.decodeFromString(OpenAiResponseObject.serializer(), lookup.bodyAsText()))
        }

    @Test
    fun responseAcceptsStructuredTextAndPreviousResponse() =
        testApplication {
            application { module(echoRuntime()) }
            val first =
                client.post("/v1/responses") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"input":[{"role":"user","content":[{"type":"input_text","text":"hello"}]}]}""")
                }
            assertEquals(HttpStatusCode.OK, first.status)
            val id =
                Json
                    .parseToJsonElement(first.bodyAsText())
                    .jsonObject
                    .getValue("id")
                    .jsonPrimitive.content
            val next =
                client.post("/v1/responses") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"input":{"text":"follow up"},"previous_response_id":"$id","max_output_tokens":7,"temperature":0}""")
                }
            assertEquals(HttpStatusCode.OK, next.status)
            val body = Json.parseToJsonElement(next.bodyAsText()).jsonObject
            assertEquals(id, body.getValue("previous_response_id").jsonPrimitive.content)
            assertTrue(next.bodyAsText().contains("(echo) You said: follow up"))
        }

    @Test
    fun chatAcceptsDocumentedIgnoredOptionsAndUnknownFields() =
        testApplication {
            application { module(echoRuntime()) }
            val request =
                """
                {
                  "model":"custom-label",
                  "messages":[{"role":"system","content":"be concise"},{"role":"user","content":"hello","name":"demo"}],
                  "max_tokens":5,"max_completion_tokens":7,"temperature":0,"top_p":0.5,
                  "n":2,"stop":["END"],"user":"demo","tools":[{"type":"function"}]
                }
                """.trimIndent()
            val response =
                client.post("/v1/chat/completions") {
                    contentType(ContentType.Application.Json)
                    setBody(request)
                }
            assertEquals(HttpStatusCode.OK, response.status)
            val body = Json.parseToJsonElement(response.bodyAsText()).jsonObject
            assertEquals("custom-label", body.getValue("model").jsonPrimitive.content)
            assertTrue(response.bodyAsText().contains("(echo) You said: hello"))
        }

    @Test
    fun chatStreamingRetainsSseHeadersAndTokenLimitAliases() =
        testApplication {
            application { module(echoRuntime()) }
            val response =
                client.post("/v1/chat/completions") {
                    contentType(ContentType.Application.Json)
                    setBody("""{"messages":[{"role":"user","content":"hello"}],"stream":true,"max_completion_tokens":7}""")
                }
            assertEquals(HttpStatusCode.OK, response.status)
            assertEquals(ContentType.Text.EventStream, response.contentType()?.withoutParameters())
            val text = response.bodyAsText()
            assertTrue(text.contains("assistant"))
            assertTrue(text.contains("stop"))
            assertTrue(text.endsWith("data: [DONE]\n\n"))
        }
}
