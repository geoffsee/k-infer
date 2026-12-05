package org.gsio.kinfer.nativetools

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.nio.file.Files
import java.nio.file.Path

internal fun readJsonObject(path: Path): JsonObject = Json.parseToJsonElement(Files.readString(path)).asObject(path.toString())

internal fun JsonElement?.asObject(name: String = "value"): JsonObject = this as? JsonObject ?: fail("Expected a JSON object: $name")

internal fun JsonObject.req(key: String): JsonElement = this[key] ?: fail("Missing required field: $key")

internal fun JsonObject.obj(key: String): JsonObject = req(key).asObject(key)

internal fun JsonObject.arr(key: String): JsonArray = req(key) as? JsonArray ?: fail("Expected a JSON array: $key")

internal fun JsonObject.str(key: String): String = this[key].stringOrNull() ?: fail("Expected a JSON string: $key")

internal fun JsonElement?.stringOrNull(): String? = (this as? JsonPrimitive)?.takeIf { it.isString }?.content

/** Lock gate truthiness: null, false, zero, empty strings, arrays, and objects are false. */
internal fun JsonElement?.truthy(): Boolean =
    when (this) {
        null, JsonNull -> false
        is JsonArray -> isNotEmpty()
        is JsonObject -> isNotEmpty()
        is JsonPrimitive -> if (isString) content.isNotEmpty() else content !in setOf("false", "0", "0.0")
    }

internal fun JsonObject.with(vararg entries: Pair<String, JsonElement>): JsonObject = JsonObject(this + entries)

internal fun Path.writeJson(
    element: JsonElement,
    sortKeys: Boolean = false,
) {
    parent?.let { Files.createDirectories(it) }
    Files.writeString(this, formatJson(element, sortKeys) + "\n")
}
