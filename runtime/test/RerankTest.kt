package org.gsio.kkt.runtime

import kotlinx.coroutines.runBlocking
import org.gsio.kkt.OpenAiRerankDocument
import org.gsio.kkt.OpenAiRerankRequest
import java.nio.file.Files
import kotlin.io.path.writeText
import kotlin.math.exp
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

private const val QUERY = "What is the capital of China?"
private const val BEIJING = "The capital of China is Beijing."
private const val GRAVITY =
    "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is " +
        "responsible for the movement of planets around the sun."

// Raw logit differences published on the Qwen3-Reranker-4B model card.
private const val BEIJING_LOGIT = 6.4375f
private const val GRAVITY_LOGIT = -14.375f

// The Transformers reference: softmax([logit(no), logit(yes)])[yes] with logit(no) = 0.
private fun referenceScore(yesLogit: Float): Float = (exp(yesLogit.toDouble()) / (1.0 + exp(yesLogit.toDouble()))).toFloat()

class Qwen3RerankTest {
    @Test
    fun promptMatchesTheOfficialJudgeTemplate() {
        val expected =
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. " +
                "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n" +
                "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n" +
                "<Query>: $QUERY\n<Document>: $BEIJING<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        assertEquals(expected, Qwen3Rerank.composePrompt(QUERY, BEIJING))
        assertEquals(expected, Qwen3Rerank.composePrompt(QUERY, BEIJING, " "))
        assertTrue("<Instruct>: Classify\n<Query>: $QUERY\n" in Qwen3Rerank.composePrompt(QUERY, BEIJING, "Classify"))
    }

    @Test
    fun rankingRejectsMalformedScores() {
        val request = OpenAiRerankRequest(query = QUERY, documents = listOf(BEIJING))
        assertFailsWith<IllegalStateException> { rankRerankResults(request, emptyList()) }
        assertFailsWith<IllegalStateException> { rankRerankResults(request, listOf(1.5f)) }
        assertFailsWith<IllegalStateException> { rankRerankResults(request, listOf(Float.NaN)) }
    }
}

private class StubRerankBackend : OpenAiMediaBackend {
    override val modelName = "stub"
    var prompts = emptyList<String>()
    var model: String? = null
    var failure: Throwable? = null

    override suspend fun embed(texts: List<String>): List<FloatArray> = error("unused")

    override suspend fun generateImage(request: OpenAiImageGeneration): ByteArray = error("unused")

    override suspend fun score(
        prompts: List<String>,
        inferModelName: String,
    ): List<Float> {
        failure?.let { throw it }
        this.prompts = prompts
        model = inferModelName
        return prompts.map { prompt ->
            referenceScore(if ("<Document>: $BEIJING" in prompt) BEIJING_LOGIT else GRAVITY_LOGIT)
        }
    }
}

class RerankServiceTest {
    @Test
    fun rerankSortsScoresAndDiscoversTheRerankModel() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                Files
                    .createDirectories(chat.config.modelRoot().resolve("ranker"))
                    .resolve("config.pbtxt")
                    .writeText("""parameters { key: "task" value: { string_value: "rerank" } }""")
                val backend = StubRerankBackend()
                val service = OpenAiCompatService(chat, mediaBackend = { backend })
                assertEquals("rerank", service.getModel("ranker")?.capability)

                val response = service.rerank(OpenAiRerankRequest(query = QUERY, documents = listOf(GRAVITY, BEIJING)))
                assertEquals("ranker", response.model)
                assertEquals("ranker", backend.model)
                assertTrue(response.id.startsWith("rerank-"))
                assertEquals(listOf(Qwen3Rerank.composePrompt(QUERY, GRAVITY), Qwen3Rerank.composePrompt(QUERY, BEIJING)), backend.prompts)
                assertEquals(listOf(1, 0), response.results.map { it.index })
                assertTrue(response.results[0].relevanceScore > 0.99f)
                assertTrue(response.results[1].relevanceScore < 0.01f)
                assertNull(response.results[0].document)
                val usage = assertNotNull(response.usage)
                assertEquals(usage.promptTokens, usage.totalTokens)
                assertEquals(0, usage.completionTokens)
            }
        }

    @Test
    fun rerankHonorsTopNDocumentsAndInstruction() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val backend = StubRerankBackend()
                val service = OpenAiCompatService(chat, mediaBackend = { backend })
                val request =
                    OpenAiRerankRequest(
                        model = "explicit@v2",
                        query = QUERY,
                        documents = listOf(GRAVITY, BEIJING, GRAVITY),
                        topN = 2,
                        returnDocuments = true,
                        instruct = "Find capitals",
                    )
                val response = service.rerank(request)
                assertEquals("explicit@v2", backend.model)
                assertTrue(backend.prompts.all { "<Instruct>: Find capitals\n" in it })
                assertEquals(listOf(1, 0), response.results.map { it.index })
                assertEquals(OpenAiRerankDocument(BEIJING), response.results[0].document)
                assertEquals(3, service.rerank(request.copy(topN = 10)).results.size)
            }
        }

    @Test
    fun invalidAndUnavailableRerankRequestsFail() =
        runBlocking<Unit> {
            echoChat().use { chat ->
                val request = OpenAiRerankRequest(query = QUERY, documents = listOf(BEIJING))
                val local = OpenAiCompatService(chat)
                assertFailsWith<IllegalArgumentException> { local.rerank(request.copy(query = " ")) }
                assertFailsWith<IllegalArgumentException> { local.rerank(request.copy(documents = emptyList())) }
                assertFailsWith<IllegalArgumentException> { local.rerank(request.copy(topN = 0)) }
                val unavailable = assertFailsWith<OpenAiCompatException> { local.rerank(request) }
                assertEquals(501, unavailable.status)
                assertEquals("rerank_unavailable", unavailable.body.code)

                val missing = assertFailsWith<OpenAiCompatException> { OpenAiCompatService(chat, mediaBackend = { null }).rerank(request) }
                assertEquals(501, missing.status)
                assertEquals("rerank_unavailable", missing.body.code)

                val failure = UnsatisfiedLinkError("broken")
                val backend = StubRerankBackend().apply { this.failure = failure }
                val failed =
                    assertFailsWith<OpenAiCompatException> { OpenAiCompatService(chat, mediaBackend = { backend }).rerank(request) }
                assertSame(failure, failed.cause)
                assertEquals("rerank_unavailable", failed.body.code)
            }
        }

    @Test
    fun scoreOutputSelectsRerankInference() {
        val model = TritonModel("ranker", "ranker", readableModelConfig { """{"output":[{"name":"SCORE","data_type":"TYPE_FP32"}]}""" })
        assertTrue(model.supportsRerank)
        assertFalse(model.supportsEmbeddings)
        assertFalse(model.supportsChatGeneration)
        assertEquals(0.75f, TritonOutputs(mapOf("SCORE" to packFp32Tensor(0.75f)), 1.0).score())
        assertFailsWith<IllegalStateException> { TritonOutputs(emptyMap(), 1.0).score() }
        assertFailsWith<IllegalStateException> {
            TritonOutputs(mapOf("SCORE" to packFp32Tensor(0.5f) + packFp32Tensor(0.5f)), 1.0).score()
        }
    }

    @Test
    fun liveRerankModelPrefersBeijingOverGravity() =
        runBlocking<Unit> {
            val repository = System.getenv("K_INFER_TEST_RERANK_REPOSITORY")
            if (repository.isNullOrBlank()) {
                println("SKIP live rerank: set K_INFER_TEST_RERANK_REPOSITORY and K_INFER_TEST_RERANK_MODEL")
                return@runBlocking
            }
            val name = System.getenv("K_INFER_TEST_RERANK_MODEL") ?: "qwen3-reranker-4b"
            val config =
                RuntimeConfig(
                    initialOpenAiKey = null,
                    initialGroqKey = null,
                    initialBackend = PreferredBackend.TritonMetal,
                    initialModelName = name,
                    initialModelRepositoryPath = repository,
                    initialModelVersion = null,
                )
            // The first rerank request loads and warms up the model on demand.
            ChatService(config, initialTritonMetal = null, startMetalAsync = false).use { chat ->
                val service = OpenAiCompatService(chat)
                assertEquals("rerank", service.getModel(name)?.capability)
                val response = service.rerank(OpenAiRerankRequest(model = name, query = QUERY, documents = listOf(GRAVITY, BEIJING)))
                assertEquals(listOf(1, 0), response.results.map { it.index })
                assertTrue(response.results[0].relevanceScore > 0.9f, "Beijing scored ${response.results[0].relevanceScore}")
                assertTrue(response.results[1].relevanceScore < 0.1f, "Gravity scored ${response.results[1].relevanceScore}")
            }
        }
}
