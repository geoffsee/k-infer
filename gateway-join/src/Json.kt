package org.gsio.kkt.join

import kotlinx.coroutines.CancellationException
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

private const val HEADER_PAIR_SIZE = 2

/** Like [runCatching], but never swallows coroutine cancellation. */
internal inline fun <T> attempt(block: () -> T): Result<T> = runCatching(block).onFailure { if (it is CancellationException) throw it }

internal fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content

/** Header pairs encoded as `[[name, value], …]`; a malformed list yields no headers. */
internal fun JsonObject.headerPairs(key: String): List<Pair<String, String>> {
    val entries = this[key] as? JsonArray ?: return emptyList()
    val pairs =
        entries.map { entry ->
            val parts = (entry as? JsonArray)?.map { (it as? JsonPrimitive)?.takeIf { value -> value.isString }?.content }
            val name = parts?.takeIf { it.size == HEADER_PAIR_SIZE }?.get(0)
            val value = parts?.takeIf { it.size == HEADER_PAIR_SIZE }?.get(1)
            if (name != null && value != null) name to value else null
        }
    return if (pairs.any { it == null }) emptyList() else pairs.filterNotNull()
}
