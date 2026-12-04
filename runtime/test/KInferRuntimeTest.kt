package org.gsio.kkt.runtime

import kotlinx.coroutines.runBlocking
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatMessage
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class KInferRuntimeTest {
    @Test
    fun startEchoExposesMeteredClient() =
        runBlocking<Unit> {
            val recorded = CopyOnWriteArrayList<Usage>()
            val meter = Meter { usage -> recorded.add(usage) }
            val runtime =
                KInferRuntime.start(
                    config = KInferConfig(backend = PreferredBackend.Echo),
                    meter = meter,
                    startMetalAsync = false,
                )
            try {
                val response =
                    runtime.client.complete(
                        OpenAiChatCompletionRequest(
                            model = "echo",
                            messages = listOf(OpenAiChatMessage(role = "user", content = "hello")),
                        ),
                    )
                assertEquals(
                    "(echo) You said: hello",
                    response.choices
                        .first()
                        .message.content,
                )
                assertEquals(1, recorded.size)
                assertEquals("echo", recorded.first().backend)
                assertEquals("echo", recorded.first().model)
                assertTrue(recorded.first().totalTokens > 0)
                assertTrue(
                    runtime
                        .openAiCompat()
                        .listModels()
                        .data
                        .any { it.id == "echo" },
                )
            } finally {
                runtime.close()
            }
        }

    @Test
    fun customClientFactoryWorksWithoutRuntime() =
        runBlocking<Unit> {
            val client = Clients.custom<String, String> { req -> "pong:$req" }
            assertEquals("pong:ping", client.complete("ping"))
        }
}
