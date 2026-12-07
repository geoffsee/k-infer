package org.gsio.kkt.runtime

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonPrimitive
import org.gsio.kkt.OpenAiChatCompletionRequest
import org.gsio.kkt.OpenAiChatMessage
import org.gsio.kkt.OpenAiResponsesRequest
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals

class EchoMeteringTest {
    @Test
    fun echoMetersRequestedModelsAcrossOpenAiEntryPoints() =
        runBlocking<Unit> {
            val usage = mutableListOf<Usage>()
            meteredEcho(usage).use { chat ->
                val api = OpenAiCompatService(chat)
                val messages = listOf(OpenAiChatMessage("user", "hello"))
                val completion = api.chatCompletion(OpenAiChatCompletionRequest(model = "chat-model", messages = messages))
                assertEquals("chat-model", completion.model)
                val response = api.createResponse(OpenAiResponsesRequest(model = "response-model", input = JsonPrimitive("hello")))
                assertEquals("response-model", response.model)
                api.streamChatCompletion(OpenAiChatCompletionRequest(model = "stream-model", messages = messages)).toList()
                api.streamResponse(OpenAiResponsesRequest(model = "response-stream-model", input = JsonPrimitive("hello"))).toList()
                assertEquals(
                    listOf("chat-model", "response-model", "stream-model", "response-stream-model"),
                    usage.map { it.model },
                )
                assertEquals(List(4) { "echo" }, usage.map { it.backend })
            }
        }

    @Test
    fun echoKeepsFallbackAndPublicFacadeMetering() =
        runBlocking<Unit> {
            val usage = mutableListOf<Usage>()
            meteredEcho(usage).use { chat ->
                val messages = listOf("user" to "hello")
                val reply = chat.generateFromMessages(messages, model = "requested")
                assertEquals("(echo) You said: hello", reply.reply)
                assertEquals("echo", reply.mode)
                chat.generateFromMessages(messages)
                chat.generateFromMessages(messages, model = " ")
                assertEquals(listOf("requested", "echo", "echo"), usage.map { it.model })
                assertEquals(List(3) { "echo" }, usage.map { it.backend })
            }
        }

    private fun meteredEcho(usage: MutableList<Usage>): ChatService =
        ChatService(
            config =
                RuntimeConfig(
                    initialOpenAiKey = null,
                    initialGroqKey = null,
                    initialBackend = PreferredBackend.Echo,
                    initialModelName = "",
                    initialModelRepositoryPath = Files.createTempDirectory("echo-metering-repo").toString(),
                    initialModelVersion = null,
                    modelStore = null,
                ),
            meter = Meter { usage.add(it) },
            startMetalAsync = false,
        )
}
