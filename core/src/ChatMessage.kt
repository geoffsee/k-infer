package org.gsio.kkt

import kotlinx.serialization.Serializable

enum class ChatRole { User, Assistant }

@Serializable
data class ChatMessage(
    val role: ChatRole,
    val text: String,
    val streaming: Boolean = false,
    val metrics: GenerationMetrics? = null,
    val errorHint: String? = null,
    val modelName: String? = null,
)
