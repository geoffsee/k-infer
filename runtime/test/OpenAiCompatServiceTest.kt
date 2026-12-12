package org.gsio.kkt.runtime

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import org.gsio.kkt.OpenAiChatCompletionChunk
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse
import org.gsio.kkt.OpenAiChatMessage
import org.gsio.kkt.OpenAiEmbeddingsRequest
import org.gsio.kkt.OpenAiImagesRequest
import org.gsio.kkt.OpenAiResponsesRequest
import java.net.InetSocketAddress
import java.nio.file.Files
import java.util.Base64
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

internal fun echoChat(
    model: String = "",
    modelStore: ModelStoreConfig? = null,
): ChatService =
    ChatService(
        config =
            RuntimeConfig(
                initialOpenAiKey = null,
                initialGroqKey = null,
                initialBackend = PreferredBackend.Echo,
                initialModelName = model,
                initialModelRepositoryPath = Files.createTempDirectory("openai-repo").toString(),
                initialModelVersion = null,
                modelStore = modelStore,
            ),
        startMetalAsync = false,
    )

class OpenAiCompatServiceTest {
    @Test
    fun modelsIncludeDiscoveredCapabilitiesAndEchoFallback() {
        echoChat().use { chat ->
            val service = OpenAiCompatService(chat)
            assertNotNull(service.getModel("echo"))
            assertNull(service.getModel("absent"))
            val repo = chat.config.modelRoot()
            Files
                .createDirectories(repo.resolve("embed"))
                .resolve("config.pbtxt")
                .writeText("""parameters { key: "task" string_value: "embed" }""")
            assertEquals(
                setOf("embed", "echo"),
                service
                    .listModels()
                    .data
                    .map { it.id }
                    .toSet(),
            )
            Files.createDirectories(repo.resolve("chat")).resolve("config.pbtxt").writeText("name: \"chat\"")
            assertEquals(
                setOf("embed", "chat"),
                service
                    .listModels()
                    .data
                    .map { it.id }
                    .toSet(),
            )
            assertEquals("embed", service.getModel("embed")!!.capability)
        }
    }

    @Test
    fun deniedBucketListingPreservesLocalLookupsAndEcho() {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/") { call -> call.use { it.sendResponseHeaders(403, -1) } }
        server.start()
        try {
            val store = ModelStoreConfig("http://127.0.0.1:${server.address.port}", "us-east-1", "models", CredentialMode.Anonymous)
            echoChat(modelStore = store).use { chat ->
                Files
                    .createDirectories(chat.config.modelRoot().resolve("embed"))
                    .resolve("config.pbtxt")
                    .writeText("""parameters { key: "task" string_value: "embed" }""")
                val api = OpenAiCompatService(chat)
                assertTrue(
                    api
                        .listModels()
                        .data
                        .map { it.id }
                        .containsAll(listOf("embed", "echo")),
                )
                assertEquals("embed", api.getModel("embed")?.capability)
                assertNull(api.getModel("missing"))
            }
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun completionResolvesRequestedConfiguredAndEchoModels() =
        runBlocking<Unit> {
            echoChat("configured").use { chat ->
                val service =
                    OpenAiCompatService(chat, OpenAiClient { OpenAiChatCompletionResponse("id", created = 1, model = it.model!!) })
                assertEquals("configured", service.chatCompletion(OpenAiChatCompletionRequest()).model)
                assertEquals("requested", service.chatCompletion(OpenAiChatCompletionRequest(model = "requested")).model)
                assertEquals("configured", service.chatCompletion(OpenAiChatCompletionRequest(model = " ")).model)
            }
            echoChat().use { chat ->
                assertEquals("echo", OpenAiCompatService(chat).chatCompletion(userRequest()).model)
            }
        }

    @Test
    fun chatStreamingEmitsRoleTextStopAndDone() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val service = OpenAiCompatService(chat)
                val request =
                    userRequest().copy(
                        maxCompletionTokens = 8,
                        temperature = 0.4,
                        messages =
                            listOf(
                                OpenAiChatMessage("assistant", null),
                                OpenAiChatMessage("user", " "),
                                OpenAiChatMessage("user", "a message longer than sixteen characters"),
                            ),
                    )
                val frames = service.streamChatCompletion(request).toList()
                assertEquals("[DONE]", frames.last())
                val chunks = frames.dropLast(1).map { Json.decodeFromString<OpenAiChatCompletionChunk>(it) }
                assertEquals(
                    "assistant",
                    chunks
                        .first()
                        .choices
                        .single()
                        .delta.role,
                )
                assertEquals(
                    "stop",
                    chunks
                        .last()
                        .choices
                        .single()
                        .finishReason,
                )
                val text =
                    chunks
                        .mapNotNull {
                            it.choices
                                .single()
                                .delta.content
                        }.joinToString("")
                assertEquals("(echo) You said: a message longer than sixteen characters", text)
                assertEquals(1, chunks.map { it.id }.distinct().size)
                assertFailsWith<IllegalArgumentException> { service.streamChatCompletion(OpenAiChatCompletionRequest()).toList() }
            }
        }

    @Test
    fun responsesAreStoredAndPreviousResponsesAreValidated() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val service = OpenAiCompatService(chat)
                val first =
                    service.createResponse(
                        OpenAiResponsesRequest(
                            input = JsonPrimitive("hello"),
                            instructions = "system",
                            maxOutputTokens = 12,
                            temperature = 0.4,
                        ),
                    )
                assertSame(first, service.getResponse(first.id))
                assertEquals(
                    "(echo) You said: hello",
                    first.output
                        .single()
                        .content
                        .single()
                        .text,
                )
                val firstUsage = assertNotNull(first.usage)
                assertEquals(firstUsage.inputTokens + firstUsage.outputTokens, firstUsage.totalTokens)
                val second = service.createResponse(OpenAiResponsesRequest(input = JsonPrimitive("next"), previousResponseId = first.id))
                assertEquals(first.id, second.previousResponseId)
                assertNull(service.getResponse("missing"))
                assertFailsWith<IllegalStateException> {
                    service.createResponse(OpenAiResponsesRequest(input = JsonPrimitive("next"), previousResponseId = "missing"))
                }
                assertFailsWith<IllegalArgumentException> { service.createResponse(OpenAiResponsesRequest()) }
                val frames =
                    service
                        .streamResponse(
                            OpenAiResponsesRequest(input = JsonPrimitive("longer streaming response text")),
                        ).toList()
                assertTrue(frames.first().startsWith("event: response.created\n"))
                assertTrue("\"in_progress\"" in frames.first())
                assertTrue(frames[1].startsWith("event: response.output_text.delta\n"))
                assertTrue(frames.last().startsWith("event: response.completed\n"))
                assertTrue(frames.all { it.endsWith("\n\n") })
            }
        }

    @Test
    fun structuredResponseInputsPreserveTextCoercion() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val service = OpenAiCompatService(chat)
                val cases =
                    listOf(
                        """[{"role":"system"},{"content":"hello"}]""" to "hello",
                        """[{"role":"user","content":[{"text":"hel"},{"text":"lo"}]}]""" to "hello",
                        """{"text":"hello"}""" to "hello",
                        """{"other":"hello"}""" to """{"other":"hello"}""",
                        """[{"content":{"other":"hello"}}]""" to """{"other":"hello"}""",
                        "42" to "42",
                    )
                cases.forEach { (input, expected) ->
                    val response = service.createResponse(OpenAiResponsesRequest(input = Json.parseToJsonElement(input)))
                    assertEquals(
                        "(echo) You said: $expected",
                        response.output
                            .single()
                            .content
                            .single()
                            .text,
                    )
                }
            }
        }

    @Test
    fun unavailableAndInvalidMediaRequestsFailActionably() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val service = OpenAiCompatService(chat)
                val embed =
                    assertFailsWith<OpenAiCompatException> { service.embeddings(OpenAiEmbeddingsRequest(input = JsonPrimitive("hello"))) }
                assertEquals(501, embed.status)
                assertEquals("embeddings_unavailable", embed.body.code)
                val image = assertFailsWith<OpenAiCompatException> { service.images(OpenAiImagesRequest(prompt = "hello")) }
                assertEquals("images_unavailable", image.body.code)
                assertFailsWith<IllegalArgumentException> { service.images(OpenAiImagesRequest(prompt = " ")) }
                assertFailsWith<IllegalArgumentException> { service.embeddings(OpenAiEmbeddingsRequest(input = JsonArray(emptyList()))) }
            }
        }

    private fun userRequest() = OpenAiChatCompletionRequest(messages = listOf(OpenAiChatMessage("user", "hello")))
}

private class FakeMedia : OpenAiMediaBackend {
    override val modelName = "fake"
    var texts = emptyList<String>()
    var embeddingModel: String? = null
    var image: OpenAiImageGeneration? = null
    var failure: Throwable? = null

    override suspend fun embed(texts: List<String>): List<FloatArray> = embed(texts, modelName)

    override suspend fun embed(
        texts: List<String>,
        inferModelName: String,
    ): List<FloatArray> {
        embeddingModel = inferModelName
        failure?.let { throw it }
        this.texts = texts
        return texts.map { floatArrayOf(it.length.toFloat(), 0.5f) }
    }

    override suspend fun generateImage(request: OpenAiImageGeneration): ByteArray {
        failure?.let { throw it }
        image = request
        return byteArrayOf(1, 2, 3)
    }
}

class OpenAiCompatMediaTest {
    @Test
    fun embeddingsCoerceInputsPreserveVectorOrderAndCountTokens() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val media = FakeMedia()
                val service = OpenAiCompatService(chat, mediaBackend = { media })
                val repo = chat.config.modelRoot()
                Files
                    .createDirectories(repo.resolve("vectors"))
                    .resolve("config.pbtxt")
                    .writeText("""parameters { key: "task" string_value: "embed" }""")
                val result = service.embeddings(OpenAiEmbeddingsRequest(input = Json.parseToJsonElement("""["hello",42,{"text":"x"}]""")))
                assertEquals("vectors", result.model)
                assertEquals("vectors", media.embeddingModel)
                assertEquals(listOf("hello", "42", """{"text":"x"}"""), media.texts)
                assertEquals(listOf(0, 1, 2), result.data.map { it.index })
                assertEquals(listOf(5f, 0.5f), result.data.first().embedding)
                val usage = assertNotNull(result.usage)
                assertEquals(usage.promptTokens, usage.totalTokens)
                assertEquals(0, usage.completionTokens)
                val named = service.embeddings(OpenAiEmbeddingsRequest("explicit@v2", JsonPrimitive("hi")))
                assertEquals("explicit@v2", named.model)
                assertEquals("explicit@v2", media.embeddingModel)
                service.embeddings(OpenAiEmbeddingsRequest(input = Json.parseToJsonElement("""{"text":"x"}""")))
                assertEquals(listOf("""{"text":"x"}"""), media.texts)
                service.embeddings(OpenAiEmbeddingsRequest(input = JsonPrimitive(42)))
                assertEquals(listOf("42"), media.texts)
            }
        }

    @Test
    fun imageGenerationTrimsPromptClampsSizeAndPreservesSeedAndEncoding() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val media = FakeMedia()
                val service = OpenAiCompatService(chat, mediaBackend = { media })
                val response = service.images(OpenAiImagesRequest(prompt = " hello ", size = " 1 × 2048 "))
                assertEquals(listOf<Byte>(1, 2, 3), Base64.getDecoder().decode(response.data.single().b64Json).toList())
                assertTrue(response.created > 0)
                assertEquals(OpenAiImageGeneration("hello", 64, 1024, 4, "hello".hashCode().toLong(), "fake"), media.image)
                service.images(OpenAiImagesRequest(model = "explicit", prompt = "hello", size = "invalid"))
                assertEquals(512, media.image!!.width)
                assertEquals(512, media.image!!.height)
                assertEquals("explicit", media.image!!.inferModelName)
                val repo = chat.config.modelRoot()
                Files
                    .createDirectories(repo.resolve("pictures"))
                    .resolve("config.pbtxt")
                    .writeText("""parameters { key: "task" string_value: "image" }""")
                service.images(OpenAiImagesRequest(prompt = "hello", size = null))
                assertEquals("pictures", media.image!!.inferModelName)
            }
        }

    @Test
    fun nativeFailuresPreserveCauseAndWireErrorDetails() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val failure = UnsatisfiedLinkError("broken")
                val media = FakeMedia().apply { this.failure = failure }
                val service = OpenAiCompatService(chat, mediaBackend = { media })
                val embed =
                    assertFailsWith<OpenAiCompatException> { service.embeddings(OpenAiEmbeddingsRequest("missing", JsonPrimitive("hi"))) }
                assertSame(failure, embed.cause)
                assertEquals(501, embed.status)
                assertTrue("missing" in embed.body.message)
                assertEquals("missing", media.embeddingModel)
                assertTrue("broken" in embed.body.message)
                val image = assertFailsWith<OpenAiCompatException> { service.images(OpenAiImagesRequest(prompt = "hi")) }
                assertSame(failure, image.cause)
                assertEquals(501, image.status)
                assertEquals("images_unavailable", image.body.code)
            }
        }
}

class HybridOpenAiClientTest {
    @Test
    fun echoClientResolvesModelsFiltersEmptyMessagesAndReturnsUsage() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val client = HybridOpenAiClient(chat)
                val request =
                    OpenAiChatCompletionRequest(
                        messages =
                            listOf(
                                OpenAiChatMessage("user", null),
                                OpenAiChatMessage("assistant", " "),
                                OpenAiChatMessage("user", "hello"),
                            ),
                    )
                val result = client.complete(request)
                assertEquals("echo", result.model)
                assertEquals(
                    "(echo) You said: hello",
                    result.choices
                        .single()
                        .message.content,
                )
                assertEquals("stop", result.choices.single().finishReason)
                val usage = assertNotNull(result.usage)
                assertEquals(usage.promptTokens + usage.completionTokens, usage.totalTokens)
                assertEquals("explicit", client.complete(request.copy(model = "explicit", maxTokens = 4, temperature = 0.5)).model)
                client.complete(request.copy(maxCompletionTokens = 4))
                assertFailsWith<IllegalArgumentException> { client.complete(OpenAiChatCompletionRequest()) }
            }
            echoChat("configured").use { chat ->
                assertEquals(
                    "configured",
                    HybridOpenAiClient(
                        chat,
                    ).complete(OpenAiChatCompletionRequest(messages = listOf(OpenAiChatMessage("user", "hi")))).model,
                )
            }
        }
}
