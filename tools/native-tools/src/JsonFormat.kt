package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

private const val INDENT = "  "

/**
 * Formats JSON with two-space indentation, `": "` key separators, and ASCII escapes, the format of the checked-in
 * locks, manifests, and evidence, so regenerated files stay byte-identical and keep identical manifest digests.
 */
fun formatJson(
    element: JsonElement,
    sortKeys: Boolean = false,
): String = buildString { appendJson(element, 0, sortKeys) }

private fun StringBuilder.appendJson(
    element: JsonElement,
    level: Int,
    sortKeys: Boolean,
) {
    when (element) {
        is JsonObject -> {
            val entries = if (sortKeys) element.entries.sortedBy { it.key } else element.entries.toList()
            appendContainer('{', '}', entries, level) { (key, value) ->
                appendQuoted(key)
                append(": ")
                appendJson(value, level + 1, sortKeys)
            }
        }

        is JsonArray -> {
            appendContainer('[', ']', element, level) { appendJson(it, level + 1, sortKeys) }
        }

        is JsonPrimitive -> {
            if (element.isString) appendQuoted(element.content) else append(element.content)
        }
    }
}

private fun <T> StringBuilder.appendContainer(
    open: Char,
    close: Char,
    items: List<T>,
    level: Int,
    item: StringBuilder.(T) -> Unit,
) {
    append(open)
    if (items.isNotEmpty()) {
        items.forEachIndexed { index, value ->
            append(if (index == 0) "\n" else ",\n")
            append(INDENT.repeat(level + 1))
            item(value)
        }
        append('\n').append(INDENT.repeat(level))
    }
    append(close)
}

private fun StringBuilder.appendQuoted(value: String) {
    append('"')
    for (c in value) {
        when {
            c == '"' -> append("\\\"")
            c == '\\' -> append("\\\\")
            c == '\n' -> append("\\n")
            c == '\r' -> append("\\r")
            c == '\t' -> append("\\t")
            c == '\b' -> append("\\b")
            c == '\u000c' -> append("\\f")
            c < ' ' || c > '~' -> append("\\u%04x".format(c.code))
            else -> append(c)
        }
    }
    append('"')
}
