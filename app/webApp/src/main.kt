package org.gsio.kkt

import androidx.compose.runtime.remember
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.window.ComposeViewport

@OptIn(ExperimentalComposeUiApi::class)
fun main() {
    ComposeViewport {
        val chatClient = remember { ChatClient() }
        ModelLoadGate(
            chatClient = chatClient,
            allowContinueOnFailure = true,
            onReady = { App(chatClient = chatClient) },
        )
    }
}
