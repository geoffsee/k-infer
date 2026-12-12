package org.gsio.kkt.server

import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.engine.cio.CIO
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.plugins.defaultRequest
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.JsonPrimitive
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse
import org.gsio.kkt.OpenAiChatMessage
import org.gsio.kkt.OpenAiEmbeddingsRequest
import org.gsio.kkt.OpenAiEmbeddingsResponse
import org.gsio.kkt.RuntimeSettingsRequest
import org.gsio.kkt.runtime.KInferConfig
import org.gsio.kkt.runtime.KInferRuntime
import org.gsio.kkt.runtime.Meter
import org.gsio.kkt.runtime.PreferredBackend
import org.gsio.kkt.runtime.TritonMetalService
import org.gsio.kkt.runtime.Usage
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * GPU-backed concurrency regressions. They skip without `TRITON_MODEL_REPOSITORY`, and run
 * outside `testApplication` because its `runTest` real-time limit is shorter than a queued load.
 */
class GpuConcurrencyRegressionTest {
    @Test
    fun inFlightGenerationSurvivesBackendSwitch() {
        val triton = gpuModelOrSkip("in-flight backend switch") ?: return
        withGpuApp(metalRuntime(triton)) { http ->
            val started = System.nanoTime()
            val outcome =
                coroutineScope {
                    val generation =
                        async {
                            val response = http.chat(triton.modelName, LONG_PROMPT, LONG_MAX_TOKENS)
                            response to elapsedMs(started)
                        }
                    withTimeout(READINESS_TIMEOUT_MS) {
                        while (pendingRequests(triton) == 0 && !generation.isCompleted) delay(10)
                    }
                    assertTrue(pendingRequests(triton) > 0 && !generation.isCompleted, "GPU request must be in flight before switch")
                    val switchedAtMs = elapsedMs(started)
                    val settings =
                        async {
                            http.post("/settings") {
                                contentType(ContentType.Application.Json)
                                setBody(RuntimeSettingsRequest(preferredBackend = "echo"))
                            }
                        }
                    val settingResponse = settings.await()
                    assertEquals(HttpStatusCode.OK, settingResponse.status, settingResponse.bodyAsText())
                    val (response, finishedAtMs) = generation.await()
                    println(
                        "in-flight switch: switchedAtMs=$switchedAtMs " +
                            "generationFinishedAtMs=$finishedAtMs settings=${settingResponse.status}",
                    )
                    assertTrue(
                        finishedAtMs > switchedAtMs,
                        "Inconclusive: generation finished before the backend switch was sent",
                    )
                    response
                }
            val body = outcome.bodyAsText()
            assertEquals(HttpStatusCode.OK, outcome.status, "In-flight GPU request failed after another client switched backend: $body")
            assertTrue("(echo)" !in body, "In-flight GPU request was answered by echo: $body")
        }
    }

    @Test
    fun moreThanTenConcurrentRequestsAllComplete() {
        val triton = gpuModelOrSkip("more than ten concurrent requests") ?: return
        withGpuApp(metalRuntime(triton)) { http ->
            val started = System.nanoTime()
            val results =
                coroutineScope {
                    List(CONCURRENT_REQUESTS) { index ->
                        async {
                            val response = http.chat(triton.modelName, "Say hello to client $index.", SHORT_MAX_TOKENS)
                            println("request $index: ${response.status} after ${elapsedMs(started)} ms")
                            response.status to response.bodyAsText().take(ERROR_PREVIEW)
                        }
                    }.awaitAll()
                }
            val failed = results.filter { it.first != HttpStatusCode.OK }
            assertTrue(failed.isEmpty(), "${failed.size}/$CONCURRENT_REQUESTS concurrent requests failed. First: ${failed.firstOrNull()}")
        }
    }

    @Test
    fun namedChatAndEmbeddingsUseTheirOwnModels() {
        val embeddingModel = System.getenv("GPU_EMBEDDING_TEST_MODEL")
        if (embeddingModel.isNullOrBlank()) {
            println("SKIP mixed inference: set GPU_EMBEDDING_TEST_MODEL to a second model in the repository")
            return
        }
        val chatModel = checkNotNull(System.getenv("TRITON_MODEL_NAME"))
        val repository = checkNotNull(System.getenv("TRITON_MODEL_REPOSITORY"))
        val usage = ConcurrentLinkedQueue<Usage>()
        val runtime =
            KInferRuntime.start(
                config =
                    KInferConfig(
                        backend = PreferredBackend.TritonMetal,
                        modelName = chatModel,
                        modelRepositoryPath = repository,
                    ),
                meter = Meter { usage.add(it) },
                startMetalAsync = false,
            )
        withGpuApp(runtime) { http ->
            assertTrue(chatModel != embeddingModel, "Use distinct chat and embedding models")
            val cold = http.embed(embeddingModel)
            assertEquals(HttpStatusCode.OK, cold.status, cold.bodyAsText())
            val server = assertNotNull(runtime.chat.metalOrNull())
            assertEquals(embeddingModel, server.modelName)
            val defaultReply = runtime.chat.generateFromMessages(listOf("user" to "Hello"), maxTokens = SHORT_MAX_TOKENS)
            assertEquals("triton-metal ($chatModel)", defaultReply.mode)
            assertEquals("triton-metal ($chatModel)", runtime.chat.reply("default", "Hello").mode)
            coroutineScope {
                val chat = async { http.chat(chatModel, "Say hello.", SHORT_MAX_TOKENS) }
                val embed = async { http.embed(embeddingModel) }
                assertEquals(HttpStatusCode.OK, chat.await().status)
                val response = embed.await()
                assertEquals(HttpStatusCode.OK, response.status, response.bodyAsText())
                val body = response.body<OpenAiEmbeddingsResponse>()
                assertEquals(embeddingModel, body.model)
                assertTrue(
                    body.data
                        .single()
                        .embedding
                        .isNotEmpty(),
                )
            }
            val missing = http.embed("unknown-embedding-model")
            assertEquals(HttpStatusCode.NotImplemented, missing.status, missing.bodyAsText())
            assertTrue("unknown-embedding-model" in missing.bodyAsText())
            val followUp = http.chat(chatModel, "Say hello again.", SHORT_MAX_TOKENS)
            assertEquals(HttpStatusCode.OK, followUp.status, followUp.bodyAsText())
            assertEquals(chatModel, followUp.body<OpenAiChatCompletionResponse>().model)
            assertEquals(List(4) { chatModel }, usage.map { it.model })
            assertTrue(server === runtime.chat.metalOrNull())
        }
    }

    private suspend fun HttpClient.embed(model: String): HttpResponse =
        post("/v1/embeddings") {
            contentType(ContentType.Application.Json)
            setBody(OpenAiEmbeddingsRequest(model, JsonPrimitive("Hello")))
        }

    private fun gpuModelOrSkip(name: String): TritonMetalService? {
        val triton = TritonMetalService.tryCreateFromEnvironment()
        if (triton == null) println("SKIP $name: set TRITON_MODEL_REPOSITORY (+ optional TRITON_MODEL_NAME)")
        return triton
    }

    private fun withGpuApp(
        runtime: KInferRuntime,
        block: suspend (HttpClient) -> Unit,
    ) = runBlocking {
        val port = System.getenv("GPU_CONCURRENCY_TEST_PORT")?.toInt() ?: DEFAULT_GPU_TEST_PORT
        require(port in 1..MAX_PORT) { "GPU_CONCURRENCY_TEST_PORT must be between 1 and $MAX_PORT" }
        val app = embeddedServer(Netty, host = "127.0.0.1", port = port) { module(runtime) }
        try {
            app.start(wait = false)
            HttpClient(CIO) {
                engine { requestTimeout = GPU_TEST_TIMEOUT_MS }
                install(ContentNegotiation) { json() }
                defaultRequest { url("http://127.0.0.1:$port") }
            }.use { http -> block(http) }
        } finally {
            app.stop()
        }
    }

    private suspend fun HttpClient.chat(
        model: String,
        prompt: String,
        maxTokens: Int,
    ): HttpResponse =
        post("/v1/chat/completions") {
            contentType(ContentType.Application.Json)
            setBody(
                OpenAiChatCompletionRequest(
                    model = model,
                    messages = listOf(OpenAiChatMessage("user", prompt)),
                    maxTokens = maxTokens,
                    temperature = 0.0,
                ),
            )
        }

    private fun elapsedMs(startedNanos: Long): Long = (System.nanoTime() - startedNanos) / NANOS_PER_MS

    // Test-only access to the same dispatcher diagnostic used by the native benchmark.
    private fun pendingRequests(service: TritonMetalService): Int {
        val field = TritonMetalService::class.java.getDeclaredField("dispatcher").apply { isAccessible = true }
        val dispatcher = field.get(service)
        val method = dispatcher.javaClass.getMethod("getPendingRequests").apply { isAccessible = true }
        return method.invoke(dispatcher) as Int
    }
}

private const val LONG_PROMPT = "Count from 1 to 1000 in words, separated by commas. Do not stop early."
private const val LONG_MAX_TOKENS = 1024
private const val SHORT_MAX_TOKENS = 16
private const val READINESS_TIMEOUT_MS = 10_000L

// One more than JavaCPP's default @Allocator(max = 10) live callback instances per FunctionPointer class.
private const val CONCURRENT_REQUESTS = 11
private const val ERROR_PREVIEW = 300
private const val NANOS_PER_MS = 1_000_000L
private const val DEFAULT_GPU_TEST_PORT = 8080
private const val MAX_PORT = 65535
private const val GPU_TEST_TIMEOUT_MS = 180_000L
