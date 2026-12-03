package org.gsio.kkt.runtime

/**
 * Observes completed inference. Implementations must not reject or reroute
 * requests — that belongs in a cloud decorator around [Client].
 */
fun interface Meter {
    fun record(usage: Usage)

    companion object {
        val None: Meter = Meter { }
    }
}

data class Usage(
    val backend: String,
    val model: String,
    val promptTokens: Int = 0,
    val completionTokens: Int = 0,
    val latencyMs: Long = 0L,
) {
    val totalTokens: Int get() = promptTokens + completionTokens
}
