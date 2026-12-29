package org.gsio.kkt.server

import io.ktor.client.request.get
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.server.testing.testApplication
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.OpenAiErrorBody
import org.gsio.kkt.runtime.OpenAiClient
import org.gsio.kkt.runtime.OpenAiCompatException
import org.gsio.kkt.runtime.OpenAiCompatService
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class OpenAiRoutesTest {
    @Test
    fun malformedJsonUsesOpenAiErrorEnvelope() =
        testApplication {
            application { module(echoRuntime()) }
            for (path in OPEN_AI_POST_PATHS) {
                val response =
                    client.post(path) {
                        contentType(ContentType.Application.Json)
                        setBody("{")
                    }
                assertEquals(HttpStatusCode.BadRequest, response.status, path)
                assertEquals("invalid_request_error", response.errorField("type"), path)
                assertTrue(response.errorField("message").isNotBlank(), path)
            }
        }

    @Test
    fun wrongFieldTypesAndMissingRequiredFieldsAreRejected() =
        testApplication {
            application { module(echoRuntime()) }
            val cases =
                mapOf(
                    "/v1/chat/completions" to """{"messages":[{"role":"user","content":[]}]}""",
                    "/v1/responses" to """{"stream":"yes"}""",
                    "/v1/embeddings" to "{}",
                    "/v1/rerank" to """{"query":"q"}""",
                    "/v1/images/generations" to "{}",
                )
            for ((path, body) in cases) {
                val response =
                    client.post(path) {
                        contentType(ContentType.Application.Json)
                        setBody(body)
                    }
                assertEquals(HttpStatusCode.BadRequest, response.status, path)
                assertEquals("invalid_request_error", response.errorField("type"), path)
            }
        }

    @Test
    fun invalidChatMessagesAreRejected() =
        testApplication {
            application { module(echoRuntime()) }
            for (body in listOf(
                "{}",
                """{"messages":[{"role":"system","content":"instructions"}]}""",
                """{"messages":[{"role":"user","content":" "}]}""",
            )) {
                val response =
                    client.post("/v1/chat/completions") {
                        contentType(ContentType.Application.Json)
                        setBody(body)
                    }
                assertEquals(HttpStatusCode.BadRequest, response.status)
                assertTrue(response.errorField("message").contains("user turn"))
            }
        }

    @Test
    fun malformedMediaModelReferencesReturnBadRequest() =
        testApplication {
            application { module(echoRuntime()) }
            val cases =
                mapOf(
                    "/v1/embeddings" to """{"model":"../bad","input":"hello"}""",
                    "/v1/rerank" to """{"model":"../bad","query":"q","documents":["d"]}""",
                    "/v1/images/generations" to """{"model":"image@","prompt":"hello"}""",
                )
            for ((path, body) in cases) {
                val response =
                    client.post(path) {
                        contentType(ContentType.Application.Json)
                        setBody(body)
                    }
                assertEquals(HttpStatusCode.BadRequest, response.status)
                assertEquals("invalid_request_error", response.errorField("type"))
            }
        }

    @Test
    fun invalidResponseInputAndPreviousIdsAreRejected() =
        testApplication {
            application { module(echoRuntime()) }
            for (body in listOf(
                "{}",
                """{"input":[]}""",
                """{"input":[{"role":"assistant","content":"hello"}]}""",
                """{"input":[{"role":"user"}]}""",
                """{"input":"hello","previous_response_id":"missing"}""",
            )) {
                val response =
                    client.post("/v1/responses") {
                        contentType(ContentType.Application.Json)
                        setBody(body)
                    }
                assertEquals(HttpStatusCode.BadRequest, response.status, body)
                assertEquals("invalid_request_error", response.errorField("type"))
            }
        }

    @Test
    fun emptyEmbeddingInputAndBlankImagePromptAreRejectedBeforeModelAvailability() =
        testApplication {
            application { module(echoRuntime()) }
            for ((path, body) in mapOf(
                "/v1/embeddings" to """{"input":[]}""",
                "/v1/rerank" to """{"query":"q","documents":[]}""",
                "/v1/images/generations" to """{"prompt":" "}""",
            )) {
                val response =
                    client.post(path) {
                        contentType(ContentType.Application.Json)
                        setBody(body)
                    }
                assertEquals(HttpStatusCode.BadRequest, response.status)
                assertEquals("invalid_request_error", response.errorField("type"))
            }
        }

    @Test
    fun modelLookupReturnsMetadataOrStructuredNotFound() =
        testApplication {
            application { module(echoRuntime()) }
            val found = client.get("/v1/models/echo")
            assertEquals(HttpStatusCode.OK, found.status)
            assertEquals(
                "echo",
                Json
                    .parseToJsonElement(found.bodyAsText())
                    .jsonObject["id"]
                    ?.jsonPrimitive
                    ?.content,
            )
            val missing = client.get("/v1/models/missing")
            assertEquals(HttpStatusCode.NotFound, missing.status)
            assertEquals("model_not_found", missing.errorField("code"))
            assertEquals("Model `missing` not found", missing.errorField("message"))
        }

    @Test
    fun responseLookupReturnsStructuredNotFound() =
        testApplication {
            application { module(echoRuntime()) }
            val response = client.get("/v1/responses/missing")
            assertEquals(HttpStatusCode.NotFound, response.status)
            assertEquals("response_not_found", response.errorField("code"))
            assertEquals("Response `missing` not found", response.errorField("message"))
        }

    @Test
    fun unavailableOperationsRetainNotImplementedEnvelopeWithAcceptedOptions() =
        testApplication {
            application { module(echoRuntime()) }
            val cases =
                mapOf(
                    "/v1/embeddings" to """{"input":[1,2,3],"dimensions":5,"encoding_format":"base64"}""",
                    "/v1/rerank" to """{"query":"q","documents":["d"],"top_n":1,"return_documents":true,"instruct":"find"}""",
                    "/ai/v1/rerank" to """{"query":"q","documents":["d"]}""",
                    "/v1/images/generations" to """{"prompt":"cube","n":2,"size":"invalid","response_format":"url"}""",
                )
            for ((path, body) in cases) {
                val response =
                    client.post(path) {
                        contentType(ContentType.Application.Json)
                        setBody(body)
                    }
                assertEquals(HttpStatusCode.NotImplemented, response.status)
                assertEquals("not_implemented_error", response.errorField("type"))
                assertTrue(response.errorField("code").endsWith("_unavailable"))
            }
        }

    @Test
    fun compatibilityExceptionRetainsStatusAndAllErrorFields() =
        testApplication {
            val runtime = echoRuntime()
            val error = OpenAiErrorBody("unsupported parameter", param = "tools", code = "unsupported")
            application {
                module(
                    runtime.chat,
                    OpenAiCompatService(
                        runtime.chat,
                        OpenAiClient {
                            throw OpenAiCompatException(HttpStatusCode.UnprocessableEntity.value, error)
                        },
                    ),
                )
            }
            val response =
                client.post("/v1/chat/completions") {
                    contentType(ContentType.Application.Json)
                    setBody("{}")
                }
            assertEquals(HttpStatusCode.UnprocessableEntity, response.status)
            assertEquals(error.message, response.errorField("message"))
            assertEquals(error.param, response.errorField("param"))
            assertEquals(error.code, response.errorField("code"))
        }

    @Test
    fun genericExceptionWithoutMessageUsesRouteFallback() =
        testApplication {
            val runtime = echoRuntime()
            application {
                module(runtime.chat, OpenAiCompatService(runtime.chat, OpenAiClient { throw IllegalStateException() }))
            }
            val response =
                client.post("/v1/chat/completions") {
                    contentType(ContentType.Application.Json)
                    setBody("{}")
                }
            assertEquals(HttpStatusCode.BadRequest, response.status)
            assertEquals("chat.completions failed", response.errorField("message"))
        }

    private suspend fun HttpResponse.errorField(name: String): String =
        Json
            .parseToJsonElement(bodyAsText())
            .jsonObject
            .getValue("error")
            .jsonObject
            .getValue(name)
            .jsonPrimitive.content

    companion object {
        private val OPEN_AI_POST_PATHS =
            listOf(
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/embeddings",
                "/v1/rerank",
                "/v1/images/generations",
            )
    }
}
