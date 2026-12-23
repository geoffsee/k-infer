package org.gsio.kkt

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch

internal data class ParameterFields(
    val tokens: String = "",
    val temperature: String = "",
    val prompt: String = "",
    val thinking: Boolean = true,
) {
    private val options =
        ChatParameters(
            maxTokens = tokens.trim().toIntOrNull(),
            temperature = temperature.trim().toDoubleOrNull(),
            systemPrompt = prompt.trim().ifEmpty { null },
            enableThinking = thinking,
        )
    val invalidLimit = tokens.isNotBlank() && (options.maxTokens ?: 0) < 1
    val invalidTemp = temperature.isNotBlank() && (options.temperature ?: Double.NaN) !in 0.0..2.0
    val valid = !invalidLimit && !invalidTemp
    val parameters = options.takeUnless { it == ChatParameters() }
}

@Composable
internal fun RequestPanel(
    state: ChatState,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val fields = state.fields
    val local = state.health?.mode?.startsWith("triton") == true
    Row(modifier.fillMaxHeight().background(chatColors.surface)) {
        VerticalDivider(color = chatColors.border)
        Column(Modifier.padding(horizontal = 16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Request parameters", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                TextButton(onClick = onClose) { Text("Close") }
            }
            HorizontalDivider(color = chatColors.border)
            Column(
                modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(vertical = 14.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) controls@{
                if (!state.supportsParameters) {
                    val scope = rememberCoroutineScope()
                    Text(
                        if (state.health == null) {
                            "Connect to check parameter support. Reset to send with defaults."
                        } else {
                            "This server only supports default settings for this backend. Reset any overrides to send."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = chatColors.secondaryText,
                    )
                    TextButton(onClick = { scope.launch { state.refreshHealth() } }) { Text("Check again") }
                    return@controls
                }
                Text(
                    "Changes apply to the next message. Leave fields blank for defaults.",
                    style = MaterialTheme.typography.bodySmall,
                    color = chatColors.secondaryText,
                )
                OutlinedTextField(
                    value = fields.tokens,
                    onValueChange = { state.fields = fields.copy(tokens = it) },
                    label = { Text("Max output tokens") },
                    placeholder = { Text(if (local) "96" else "Default") },
                    isError = fields.invalidLimit,
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                if (fields.invalidLimit) FieldError("Enter a positive whole number.")
                OutlinedTextField(
                    value = fields.temperature,
                    onValueChange = { state.fields = fields.copy(temperature = it) },
                    label = { Text("Temperature (0–2)") },
                    placeholder = { Text(if (local) "0" else "Default") },
                    isError = fields.invalidTemp,
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                if (fields.invalidTemp) FieldError("Enter a number from 0 to 2.")
                OutlinedTextField(
                    value = fields.prompt,
                    onValueChange = { state.fields = fields.copy(prompt = it) },
                    label = { Text("System instructions") },
                    placeholder = { Text("How should the assistant respond?") },
                    minLines = 3,
                    maxLines = 6,
                    modifier = Modifier.fillMaxWidth(),
                )
                if (local) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text("Thinking", style = MaterialTheme.typography.titleMedium)
                            Text("On supported models", style = MaterialTheme.typography.bodySmall, color = chatColors.secondaryText)
                        }
                        Switch(
                            modifier =
                                Modifier.semantics {
                                    contentDescription = "Thinking"
                                },
                            checked = fields.thinking,
                            onCheckedChange = {
                                state.fields =
                                    fields.copy(thinking = it)
                            },
                        )
                    }
                }
            }
            HorizontalDivider(color = chatColors.border)
            TextButton(onClick = { state.fields = ParameterFields() }, enabled = fields != ParameterFields()) {
                Text("Reset to defaults")
            }
        }
    }
}

@Composable
private fun FieldError(message: String) {
    Text(message, style = MaterialTheme.typography.bodySmall, color = chatColors.danger)
}
