package org.gsio.kkt

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

internal class SettingsState(
    private val chatClient: ChatClient,
    health: ServerHealthResponse?,
) {
    var baseUrl by mutableStateOf(chatClient.baseUrl)
    var apiToken by mutableStateOf("")
    var backend by mutableStateOf(health?.preferredBackend ?: "auto")
    val switchingServer get() = baseUrl.trim().trimEnd('/') != chatClient.baseUrl.trimEnd('/')
    val acceptsToken get() = backend in listOf("auto", "openai", "groq")
    var busy by mutableStateOf(false)
    var error by mutableStateOf<String?>(null)

    // Settings failures may originate in transport or decoding.
    @Suppress("TooGenericExceptionCaught")
    suspend fun save(onSaved: () -> Unit) {
        val url = baseUrl.trim().trimEnd('/')
        val connect = switchingServer
        busy = true
        error = null
        try {
            if (connect) {
                // Check the destination before switching. Never copy settings between servers.
                chatClient.health(url)
                chatClient.updateBaseUrl(url)
            } else {
                val request = settingsRequest() ?: return
                chatClient.applySettings(request)
            }
            onSaved()
        } catch (e: Exception) {
            val (msg, hint) = ConnectionHints.forThrowable(e, url)
            error = "$msg — $hint"
        } finally {
            busy = false
        }
    }

    private fun settingsRequest(): RuntimeSettingsRequest? {
        val token = apiToken.trim().takeIf { acceptsToken && it.isNotEmpty() }
        val provider =
            when {
                token == null -> null
                token.startsWith("gsk_") -> "groq"
                token.startsWith("sk-") -> "openai"
                else -> backend
            }
        // "auto" cannot be reconciled with a token, and an explicit provider that
        // disagrees with the chosen backend would send the key to the wrong place.
        val providerConflicts = provider == "auto" || (provider != null && backend != "auto" && provider != backend)
        if (providerConflicts) {
            error = "Choose the provider that matches this token."
            return null
        }
        return RuntimeSettingsRequest(
            openAiApiKey = token.takeIf { provider == "openai" },
            groqApiKey = token.takeIf { provider == "groq" },
            preferredBackend = backend,
        )
    }
}
