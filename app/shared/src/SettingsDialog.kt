package org.gsio.kkt

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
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
        containerColor = chatColors.panel,
        titleContentColor = chatColors.text,
        textContentColor = chatColors.secondaryText,
        title = { Text("Settings", style = MaterialTheme.typography.titleLarge) },
        text = { SettingsFields(state) },
        confirmButton = {
            TextButton(
                enabled = !state.busy,
                onClick = { scope.launch { state.save(onSaved) } },
            ) { Text(if (state.switchingServer) "Connect" else "Save") }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}

@Composable
private fun SettingsFields(state: SettingsState) {
    Column(modifier = Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        SettingsField(value = state.baseUrl, onValueChange = { state.baseUrl = it }, label = "Server URL")
        if (state.switchingServer) {
            Text("Connect to load this server’s settings.", style = MaterialTheme.typography.bodySmall)
        } else {
            ProviderPicker(state)
            if (state.acceptsToken) {
                SettingsField(
                    value = state.apiToken,
                    onValueChange = { state.apiToken = it },
                    label = "API Token",
                    visualTransformation = PasswordVisualTransformation(),
                )
                Text(
                    "The server uses this token for OpenAI or Groq. Leave blank to keep existing keys.",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
        state.error?.let {
            Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
        }
    }
}

private val providers =
    linkedMapOf(
        "auto" to "Automatic",
        "triton-metal" to "Server model (Triton)",
        "openai" to "OpenAI",
        "groq" to "Groq",
        "gateway" to "Gateway",
        "echo" to "Echo (testing)",
    )

@Composable
private fun ProviderPicker(state: SettingsState) {
    var expanded by remember { mutableStateOf(false) }
    Text("Inference provider", style = MaterialTheme.typography.bodySmall)
    Box {
        OutlinedButton(
            onClick = { expanded = true },
            modifier = Modifier.fillMaxWidth(),
            shape = MaterialTheme.shapes.small,
        ) {
            Text(providers[state.backend] ?: state.backend, modifier = Modifier.weight(1f), color = chatColors.text)
            Text("▾", color = chatColors.secondaryText)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            providers.forEach { (id, label) ->
                DropdownMenuItem(
                    text = { Text(label) },
                    onClick = {
                        if (state.backend != id) state.apiToken = ""
                        state.backend = id
                        state.error = null
                        expanded = false
                    },
                )
            }
        }
    }
}

@Composable
private fun SettingsField(
    value: String,
    onValueChange: (String) -> Unit,
    label: String,
    visualTransformation: VisualTransformation = VisualTransformation.None,
) {
    OutlinedTextField(
        value = value,
        onValueChange = onValueChange,
        label = { Text(label) },
        singleLine = true,
        visualTransformation = visualTransformation,
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.small,
        colors =
            OutlinedTextFieldDefaults.colors(
                focusedBorderColor = chatColors.accent.copy(alpha = 0.7f),
                unfocusedBorderColor = chatColors.border,
                focusedLabelColor = chatColors.accent,
                unfocusedLabelColor = chatColors.subtleText,
                focusedTextColor = chatColors.text,
                unfocusedTextColor = chatColors.text,
                cursorColor = chatColors.cursor,
            ),
    )
}
