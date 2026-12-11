package org.gsio.kkt.runtime

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.FlowCollector
import org.gsio.kkt.StreamEvent

internal const val SYSTEM_PROMPT = "You are a helpful assistant. Answer concisely."
private const val SOFT_CHUNK_SIZE = 16
private const val WORD_LOOKAHEAD = 24
private const val HISTORY_MESSAGE_LIMIT = 12

internal data class ChatInput(
    val system: String,
    val history: List<Pair<String, String>>,
    val user: String,
    val maxTokens: Int? = 96,
    val temperature: Float = 0.2f,
) {
    companion object {
        fun fromMessages(
            messages: List<Pair<String, String>>,
            maxTokens: Int?,
            temperature: Float,
        ): ChatInput {
            val system = messages.firstOrNull { it.first == "system" }?.second ?: SYSTEM_PROMPT
            val history = messages.filter { it.first == "user" || it.first == "assistant" }
            val lastUser = history.lastOrNull { it.first == "user" }?.second ?: error("At least one user message is required")
            val prior = if (history.lastOrNull()?.first == "user") history.dropLast(1) else history
            return ChatInput(system, prior, lastUser, maxTokens, temperature)
        }
    }
}

@JvmOverloads
internal fun buildChatMlPrompt(
    input: ChatInput,
    enableThinking: Boolean = true,
): String =
    buildString {
        append("<|im_start|>system\n")
        append(input.system)
        append("<|im_end|>\n")
        for ((role, text) in input.history) {
            append("<|im_start|>").append(role).append('\n')
            append(text)
            append("<|im_end|>\n")
        }
        append("<|im_start|>user\n")
        append(input.user)
        append("<|im_end|>\n")
        append("<|im_start|>assistant\n")
        if (!enableThinking) append("<think></think>")
    }

internal suspend fun FlowCollector<StreamEvent>.emitChunks(text: String) {
    if (text.isEmpty()) {
        emit(StreamEvent(type = "token", text = ""))
        return
    }
    var i = 0
    while (i < text.length) {
        currentCoroutineContext().ensureActive()
        val end = nextChunkEnd(text, i)
        emit(StreamEvent(type = "token", text = text.substring(i, end)))
        i = end
    }
}

internal fun nextChunkEnd(
    text: String,
    start: Int,
): Int {
    val soft = minOf(start + SOFT_CHUNK_SIZE, text.length)
    if (soft == text.length) return soft
    val space = text.indexOf(' ', soft)
    return if (space in soft until minOf(soft + WORD_LOOKAHEAD, text.length)) space + 1 else soft
}

internal fun appendTurn(
    history: ArrayDeque<Pair<String, String>>,
    user: String,
    assistant: String,
) {
    history.addLast("user" to user)
    history.addLast("assistant" to assistant)
    while (history.size > HISTORY_MESSAGE_LIMIT) history.removeFirst()
}
