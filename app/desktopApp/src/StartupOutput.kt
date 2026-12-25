package org.gsio.kkt

private const val KEPT_LINES = 200
private const val CAUSE_LINES = 2
private const val ERROR_LINES = 3
private const val LAST_LINES = 5
private const val LINE_LIMIT = 400
private const val SUMMARY_LIMIT = 800
private const val SHORTEST_SECRET = 6

private val secretName = Regex("TOKEN|SECRET|PASSWORD|KEY|URL", RegexOption.IGNORE_CASE)
private val ansi = Regex("\u001B\\[[0-9;]*m")
private val redactions =
    listOf(
        Regex("\\b[a-z][a-z0-9+.-]*://[^\\s\"']+", RegexOption.IGNORE_CASE) to "<url>",
        Regex("\\b(?:\\d{1,3}\\.){3}\\d{1,3}(?::\\d+)?") to "<address>",
        Regex("(?<=UnknownHostException: )\\S+") to "<host>",
        Regex("\\b(?:ejt_|ejs_|sk-|gsk_)[A-Za-z0-9_\\-.]+|\\bAKIA[0-9A-Z]{12,}") to "<redacted>",
        Regex("(?<=Bearer )\\S+", RegexOption.IGNORE_CASE) to "<redacted>",
        Regex("((?:token|secret|password|api[_-]?key|access[_-]?key(?:[_-]?id)?)\\s*[=:]\\s*)\\S+", RegexOption.IGNORE_CASE) to
            "$1<redacted>",
    )

/** The end of a child server's output, turned into a short reason that is safe to show. */
internal class StartupOutput(
    environment: Map<String, String>,
) {
    private val secrets = environment.filter { secretName.containsMatchIn(it.key) && it.value.length >= SHORTEST_SECRET }.values
    private val lines = ArrayDeque<String>()

    @Synchronized
    fun add(line: String) {
        lines.addLast(line)
        if (lines.size > KEPT_LINES) lines.removeFirst()
    }

    /** Root causes when the output has a Java stack trace, otherwise its last messages. */
    @Synchronized
    fun summary(): String {
        val messages =
            lines
                .map { it.replace(ansi, "").trim() }
                .filterNot { it.isEmpty() || it.startsWith("at ") || it.startsWith("... ") }
        val causes = messages.filter { it.startsWith("Caused by:") }.takeLast(CAUSE_LINES)
        val errors = messages.filter { "Exception" in it || "error" in it.lowercase() }.takeLast(ERROR_LINES)
        return causes
            .ifEmpty { errors }
            .ifEmpty { messages.takeLast(LAST_LINES) }
            .joinToString("\n") { sanitize(it.removePrefix("Caused by: ").removePrefix("java.lang.")).take(LINE_LIMIT) }
            .take(SUMMARY_LIMIT)
    }

    private fun sanitize(line: String): String {
        val known = secrets.fold(line) { text, secret -> text.replace(secret, "<redacted>") }
        return redactions.fold(known) { text, (pattern, replacement) -> pattern.replace(text, replacement) }
    }
}
