package org.gsio.kkt

import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class OpenAiCompatModelsTest {
    @Test
    fun snakeCaseWireNamesRemainUnchanged() {
        val json = Json { encodeDefaults = true }
        val model = OpenAiModel("tiny", ownedBy = "owner")
        assertTrue("\"owned_by\":\"owner\"" in json.encodeToString(model))
        assertEquals(model, json.decodeFromString<OpenAiModel>(json.encodeToString(model)))
        val image = OpenAiImageData("png", "https://test", "revised")
        val encoded = json.encodeToString(image)
        assertTrue("\"b64_json\":\"png\"" in encoded)
        assertTrue("\"revised_prompt\":\"revised\"" in encoded)
        assertEquals(image, json.decodeFromString<OpenAiImageData>(encoded))
        val response = OpenAiResponseObject("r", createdAt = 123L, model = "tiny")
        assertTrue("\"created_at\":123" in json.encodeToString(response))
        assertEquals(response, json.decodeFromString<OpenAiResponseObject>(json.encodeToString(response)))
    }

    @Test
    fun chatRequestsAndResultsRoundTripEveryField() {
        val request =
            OpenAiChatCompletionRequest(
                "tiny",
                listOf(OpenAiChatMessage("user", "hello", "name")),
                0.5,
                12,
                13,
                true,
                0.9,
                2,
                JsonPrimitive("stop"),
                "user",
                OpenAiChatTemplateOptions(enableThinking = false),
            )
        assertRoundTrip(request)
        assertTrue(
            "\"chat_template_kwargs\":{\"enable_thinking\":false}" in Json.encodeToString(request),
        )
        assertRoundTrip(OpenAiChatCompletionRequest())
        assertRoundTrip(OpenAiModelList(data = listOf(OpenAiModel("tiny"))))
        val message = OpenAiChatMessage("assistant")
        val usage = OpenAiUsage(2, 3, 5)
        assertRoundTrip(
            OpenAiChatCompletionResponse(
                "c",
                created = 1,
                model = "tiny",
                choices = listOf(OpenAiChatChoice(message = message)),
                usage = usage,
            ),
        )
        assertRoundTrip(OpenAiChatCompletionResponse("c", created = 1, model = "tiny"))
        assertRoundTrip(
            OpenAiChatCompletionChunk(
                "c",
                created = 1,
                model = "tiny",
                choices = listOf(OpenAiChatChunkChoice(delta = OpenAiChatDelta("assistant", "text"), finishReason = "stop")),
                usage = usage,
            ),
        )
        assertRoundTrip(OpenAiChatCompletionChunk("c", created = 1, model = "tiny"))
        assertRoundTrip(OpenAiChatChunkChoice())
        assertRoundTrip(OpenAiUsage())
    }

    @Test
    fun responseEmbeddingImageAndErrorDefaultsAreStable() {
        assertRoundTrip(OpenAiResponsesRequest("tiny", JsonPrimitive("hello"), "system", 0.5, 10, true, "prev"))
        assertRoundTrip(OpenAiResponsesRequest())
        val part = OpenAiResponseContentPart(text = "hello")
        assertRoundTrip(
            OpenAiResponseObject(
                "r",
                createdAt = 1,
                model = "tiny",
                output = listOf(OpenAiResponseOutputItem("m", content = listOf(part))),
                usage = OpenAiResponseUsage(1, 2, 3),
                previousResponseId = "prev",
                error = OpenAiErrorBody("oops"),
            ),
        )
        assertRoundTrip(OpenAiResponseContentPart())
        assertRoundTrip(OpenAiResponseUsage())
        assertRoundTrip(OpenAiEmbeddingsRequest(input = JsonPrimitive("hello")))
        assertRoundTrip(OpenAiEmbeddingsRequest("tiny", JsonPrimitive("hello"), "base64", 2, "user"))
        assertRoundTrip(OpenAiEmbeddingsResponse(model = "tiny"))
        assertRoundTrip(
            OpenAiEmbeddingsResponse(
                data = listOf(OpenAiEmbeddingData(embedding = listOf(0.5f), index = 0)),
                model = "tiny",
                usage = OpenAiUsage(),
            ),
        )
        assertRoundTrip(OpenAiImagesRequest(prompt = "hello"))
        assertRoundTrip(OpenAiImagesRequest("tiny", "hello", 2, "64x64", "url", "high", "vivid", "user"))
        assertRoundTrip(OpenAiImagesResponse(1, listOf(OpenAiImageData())))
        assertRoundTrip(OpenAiImagesResponse(1))
        assertRoundTrip(OpenAiErrorResponse(OpenAiErrorBody("oops", "type", "param", "code")))
    }

    @Test
    fun rerankWireNamesFollowCohereAndOmitAbsentDocuments() {
        val json = Json { encodeDefaults = true }
        val request =
            json.decodeFromString<OpenAiRerankRequest>(
                """{"model":"ranker","query":"q","documents":["a","b"],"top_n":1,"return_documents":true,"instruct":"find"}""",
            )
        assertEquals(OpenAiRerankRequest("ranker", "q", listOf("a", "b"), 1, true, "find"), request)
        assertRoundTrip(request)
        assertRoundTrip(OpenAiRerankRequest(query = "q", documents = listOf("a")))
        assertRoundTrip(OpenAiRerankResponse("id", model = "ranker"))
        val plain = json.encodeToString(OpenAiRerankResult(0, 0.5f))
        assertEquals("""{"index":0,"relevance_score":0.5}""", plain)
        val withDocument = OpenAiRerankResult(1, 0.25f, OpenAiRerankDocument("b"))
        assertTrue("\"document\":{\"text\":\"b\"}" in json.encodeToString(withDocument))
        assertRoundTrip(OpenAiRerankResponse("id", listOf(withDocument), "ranker", OpenAiUsage()))
    }

    private inline fun <reified T> assertRoundTrip(value: T) {
        assertEquals(value, Json.decodeFromString<T>(Json.encodeToString(value)))
    }
}
