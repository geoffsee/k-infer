package org.gsio.kkt.server

import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.server.testing.testApplication
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.gsio.kkt.OpenAiRerankResponse
import org.gsio.kkt.runtime.OpenAiCompatService
import org.gsio.kkt.runtime.OpenAiImageGeneration
import org.gsio.kkt.runtime.OpenAiMediaBackend
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse

private class StubRerankMedia : OpenAiMediaBackend {
    override val modelName = "ranker"

    override suspend fun embed(texts: List<String>): List<FloatArray> = error("unused")

    override suspend fun generateImage(request: OpenAiImageGeneration): ByteArray = error("unused")

    override suspend fun score(
        prompts: List<String>,
        inferModelName: String,
    ): List<Float> = prompts.map { if ("Beijing" in it) 0.99f else 0.01f }
}

class RerankRoutesTest {
    @Test
    fun rerankRouteReturnsSortedCohereResults() =
        testApplication {
            val runtime = echoRuntime()
            application {
                module(runtime.chat, OpenAiCompatService(runtime.chat, mediaBackend = { StubRerankMedia() }))
            }
            val body = """{"query":"What is the capital of China?","documents":["Gravity attracts bodies.","Beijing."],"top_n":2}"""
            for (path in listOf("/v1/rerank", "/ai/v1/rerank")) {
                val response =
                    client.post(path) {
                        contentType(ContentType.Application.Json)
                        setBody(body)
                    }
                assertEquals(HttpStatusCode.OK, response.status, path)
                val text = response.bodyAsText()
                val parsed = Json.decodeFromString<OpenAiRerankResponse>(text)
                assertEquals("ranker", parsed.model)
                assertEquals(listOf(1, 0), parsed.results.map { it.index })
                val first =
                    Json
                        .parseToJsonElement(text)
                        .jsonObject
                        .getValue("results")
                        .jsonArray
                        .first()
                        .jsonObject
                assertEquals("0.99", first.getValue("relevance_score").jsonPrimitive.content)
                assertFalse("document" in first)
            }
        }
}
