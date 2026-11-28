package org.gsio.kkt

import kotlinx.serialization.Serializable

enum class ChatRole { User, Assistant }

@Serializable
data class ChatMessage(
    val role: ChatRole,
    val text: String,
)

@Serializable
data class ChatRequest(
    val sessionId: String,
    val message: String,
)

@Serializable
data class ChatResponse(
    val reply: String,
)
