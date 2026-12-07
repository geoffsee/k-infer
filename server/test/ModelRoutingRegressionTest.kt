package org.gsio.kkt.server

import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.http.contentType
import io.ktor.server.testing.testApplication
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.serialization.json.Json
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatCompletionResponse
import org.gsio.kkt.OpenAiChatMessage
import org.gsio.kkt.runtime.Meter
import org.gsio.kkt.runtime.Usage
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.test.Test
import kotlin.test.assertEquals

class ModelRoutingRegressionTest {
    @Test
    fun concurrentClientsMustNotMislabelEchoAsDifferentRequestedModels() =
        testApplication {
            val usage = ConcurrentLinkedQueue<Usage>()
            application { module(echoRuntime(Meter { usage.add(it) })) }
            startApplication()
            val json = Json { ignoreUnknownKeys = true }
            val requestedModels = listOf("model-a", "model-b")
            val clients = List(requestedModels.size) { createClient {} }
            val responses =
                coroutineScope {
                    requestedModels
                        .mapIndexed { index, model ->
                            async {
                                val response =
                                    clients[index].post("/v1/chat/completions") {
                                        contentType(ContentType.Application.Json)
                                        setBody(
                                            json.encodeToString(
                                                OpenAiChatCompletionRequest(
                                                    model = model,
                                                    messages = listOf(OpenAiChatMessage("user", "hello")),
                                                ),
                                            ),
                                        )
                                    }
                                assertEquals(HttpStatusCode.OK, response.status)
                                json.decodeFromString<OpenAiChatCompletionResponse>(response.bodyAsText())
                            }
                        }.awaitAll()
                }

            assertEquals(requestedModels, responses.map { it.model })
            assertEquals(
                listOf("(echo) You said: hello", "(echo) You said: hello"),
                responses.map {
                    it.choices
                        .single()
                        .message.content
                },
            )
            assertEquals(listOf("echo", "echo"), usage.map { it.backend }.sorted())
            assertEquals(
                responses.map { it.model }.sorted(),
                usage.map { it.model }.sorted(),
                "Successful responses must name the models that actually generated their replies, not merely copy the requested models",
            )
        }
}
