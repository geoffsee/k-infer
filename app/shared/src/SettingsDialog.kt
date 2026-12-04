package org.gsio.kkt

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch

@Composable
internal fun SettingsDialog(
    chatClient: ChatClient,
    health: ServerHealthResponse?,
    onDismiss: () -> Unit,
    onSaved: () -> Unit,
) {
    val state = remember { SettingsState(chatClient, health) }
    val scope = rememberCoroutineScope()
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Settings") },
        text = { SettingsFields(state) },
        confirmButton = {
            TextButton(
                enabled = !state.busy,
                onClick = { scope.launch { state.save(onSaved) } },
            ) { Text("Save") }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}

@Composable
private fun SettingsFields(state: SettingsState) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(
            value = state.baseUrl,
            onValueChange = { state.baseUrl = it },
            label = { Text("Server URL") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = state.modelRepo,
            onValueChange = { state.modelRepo = it },
            label = { Text("Model repository path") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = state.modelName,
            onValueChange = { state.modelName = it },
            label = { Text("Model name (subdir under repository)") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = state.backend,
            onValueChange = { state.backend = it },
            label = { Text("Backend (auto|triton-metal|openai|groq|echo)") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = state.openAiKey,
            onValueChange = { state.openAiKey = it },
            label = { Text("OpenAI API key") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = state.groqKey,
            onValueChange = { state.groqKey = it },
            label = { Text("Groq API key") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        Text(
            text =
                "Repository is a Triton model repo (e.g. ./models or a folder of Qwen/Llama dirs). " +
                    "Keys stay in the running server only.",
            style = MaterialTheme.typography.bodySmall,
        )
        state.error?.let {
            Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
        }
    }
}
