package org.gsio.kkt

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

internal class SettingsState(
    private val chatClient: ChatClient,
    health: ServerHealthResponse?,
) {
    var baseUrl by mutableStateOf(chatClient.baseUrl)
    var openAiKey by mutableStateOf("")
    var groqKey by mutableStateOf("")
    var backend by mutableStateOf(health?.preferredBackend ?: "auto")
    var modelRepo by mutableStateOf(health?.modelRepositoryPath.orEmpty())
    var modelName by mutableStateOf(health?.selectedModel.orEmpty())
    var busy by mutableStateOf(false)
    var error by mutableStateOf<String?>(null)

    // Settings failures may originate in transport or decoding.
    @Suppress("TooGenericExceptionCaught")
    suspend fun save(onSaved: () -> Unit) {
        busy = true
        error = null
        try {
            chatClient.updateBaseUrl(baseUrl)
            chatClient.applySettings(
                RuntimeSettingsRequest(
                    openAiApiKey = openAiKey.takeIf { it.isNotBlank() },
                    groqApiKey = groqKey.takeIf { it.isNotBlank() },
                    preferredBackend = backend,
                    modelRepositoryPath = modelRepo.takeIf { it.isNotBlank() },
                    modelName = modelName.takeIf { it.isNotBlank() },
                ),
            )
            onSaved()
        } catch (e: Exception) {
            val (msg, hint) = ConnectionHints.forThrowable(e, chatClient.baseUrl)
            error = "$msg — $hint"
            busy = false
        }
    }
}
