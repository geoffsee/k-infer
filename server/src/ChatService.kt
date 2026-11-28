package org.gsio.kkt.server

import ai.koog.agents.chatMemory.feature.ChatMemory
import ai.koog.agents.core.agent.AIAgent
import ai.koog.prompt.executor.clients.openai.OpenAIModels
import ai.koog.prompt.executor.model.PromptExecutor
import java.util.concurrent.ConcurrentHashMap

/**
 * Replies to a chat message using:
 * 1. In-process Triton Inference Server + custom Metal backend (`TritonMetalService`) when configured/present,
 * 2. Koog OpenAI agent when `OPENAI_API_KEY` is set, or
 * 3. Offline echo fallback when neither engine is configured.
 */
class ChatService(
    apiKey: String?,
    val tritonMetal: TritonMetalService? = null,
) : AutoCloseable {

    private val systemPrompt = "You are a helpful assistant. Answer concisely."
    private val sessions = ConcurrentHashMap<String, ArrayDeque<Pair<String, String>>>()

    private val agent = apiKey
        ?.takeIf { it.isNotBlank() }
        ?.let { key ->
            AIAgent(
                promptExecutor = PromptExecutor.builder().openAI(key).build(),
                llmModel = OpenAIModels.Chat.GPT4oMini,
                systemPrompt = systemPrompt,
            ) {
                install(ChatMemory) {
                    windowSize(20)
                }
            }
        }

    fun backendMode(): String = when {
        tritonMetal != null -> "triton-metal (${tritonMetal.modelName})"
        agent != null -> "koog-openai"
        else -> "echo"
    }

    suspend fun reply(sessionId: String, message: String): String {
        val trimmed = message.trim()

        if (tritonMetal != null) {
            val history = sessions.computeIfAbsent(sessionId) { ArrayDeque() }
            val chatMl = synchronized(history) {
                buildChatMlPrompt(history, trimmed)
            }
            val generated = tritonMetal.generate(chatMl)
            synchronized(history) {
                history.addLast("user" to trimmed)
                history.addLast("assistant" to generated)
                while (history.size > 12) {
                    history.removeFirst()
                }
            }
            return generated
        }

        val live = agent
        return if (live != null) {
            live.run(trimmed, sessionId)
        } else {
            "(no OPENAI_API_KEY set) You said: $trimmed"
        }
    }

    private fun buildChatMlPrompt(
        history: Iterable<Pair<String, String>>,
        userMessage: String,
    ): String = buildString {
        append("<|im_start|>system\n")
        append(systemPrompt)
        append("<|im_end|>\n")
        for ((role, text) in history) {
            append("<|im_start|>").append(role).append('\n')
            append(text)
            append("<|im_end|>\n")
        }
        append("<|im_start|>user\n")
        append(userMessage)
        append("<|im_end|>\n")
        append("<|im_start|>assistant\n")
    }

    override fun close() {
        tritonMetal?.close()
    }
}
