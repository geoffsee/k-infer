package org.gsio.kinfer.devtools

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

internal fun decodeObject(text: String): JsonObject = Json.parseToJsonElement(text).jsonObject

internal fun JsonObject.text(name: String): String = getValue(name).jsonPrimitive.content

internal fun checkApi(
    kind: String,
    body: JsonObject,
) {
    when (kind) {
        "health" -> {
            check(body.getValue("serverReady").jsonPrimitive.boolean && body.getValue("modelReady").jsonPrimitive.boolean) {
                "server/model not ready"
            }
            println(
                "health: ${body.text("mode")} triton ${body.text("tritonApiVersion")} " +
                    "model ${body.text("modelName")} load ${body.getValue("modelLoad").jsonObject.text("state")}",
            )
        }

        "models" -> {
            println("models: ${modelIds(body)}")
        }

        "chat" -> {
            val content =
                body
                    .getValue("choices")
                    .jsonArray
                    .first()
                    .jsonObject
                    .getValue("message")
                    .jsonObject
                    .text("content")
                    .trim()
            check(content.isNotEmpty()) { "empty completion" }
            println("completion: ${content.take(COMPLETION_PREVIEW_LENGTH)}")
        }

        else -> {
            throw org.gsio.kinfer.nativetools
                .UsageException("Unknown API check: $kind")
        }
    }
}

internal fun modelIds(body: JsonObject): List<String> = body.getValue("data").jsonArray.map { it.jsonObject.text("id") }

private const val COMPLETION_PREVIEW_LENGTH = 60
