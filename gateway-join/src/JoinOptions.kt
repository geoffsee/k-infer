package org.gsio.kkt.join

import java.nio.file.Files
import java.nio.file.Path

private const val DEFAULT_GATEWAY_URL = "ws://127.0.0.1:8787"
private const val BOOTSTRAP_PREFIX = "ejt_"

/**
 * Settings for the gateway join client. Secrets are redacted from [toString].
 */
data class JoinOptions(
    val gatewayUrl: String,
    val token: String,
    val localBase: String = DEFAULT_LOCAL_BASE,
    /** Quota identity injected as `x-user-id` on upstream calls. Setting it enables proxy mode. */
    val upstreamUserId: String? = null,
    val upstreamTimeoutSeconds: Long = DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
    val name: String? = null,
    val instanceId: String? = null,
    val instanceIdFile: Path = Path.of(DEFAULT_INSTANCE_ID_FILE),
) {
    fun validate() {
        require(token.startsWith(BOOTSTRAP_PREFIX)) { "JOIN_TOKEN must be a long-lived bootstrap token (ejt_…)" }
        require(upstreamTimeoutSeconds >= 1) { "UPSTREAM_TIMEOUT_SECS must be >= 1" }
    }

    override fun toString(): String = "JoinOptions(gatewayUrl=<redacted>, token=<redacted>, localBase=<redacted>)"

    companion object {
        const val DEFAULT_LOCAL_BASE = "http://127.0.0.1:8080"
        const val DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 1200L
        const val DEFAULT_INSTANCE_ID_FILE = ".edge-instance-id"
        const val FILE_NAME = ".env.join"

        /**
         * Reads the environment and an untracked `.env.join` file; environment values win.
         * Returns null when no join token is configured. [overrides] win over both.
         */
        fun fromEnv(
            environment: Map<String, String> = System.getenv(),
            workingDirectory: Path = Path.of(System.getProperty("user.dir")),
            overrides: Map<String, String> = emptyMap(),
            defaultLocalBase: String = DEFAULT_LOCAL_BASE,
        ): JoinOptions? {
            val file = findFile(environment["K_INFER_HOME"], workingDirectory)
            val values = Values(overrides, environment, file?.let(::readDotEnv).orEmpty())
            val token = values["JOIN_TOKEN", "EDGE_JOIN_TOKEN"] ?: return null
            val base = file?.parent ?: workingDirectory
            return JoinOptions(
                gatewayUrl = values["GATEWAY_URL", "EDGE_GATEWAY_URL"] ?: DEFAULT_GATEWAY_URL,
                token = token,
                localBase = normalizeLocalBase(values["LOCAL_BASE"] ?: defaultLocalBase),
                upstreamUserId = values["UPSTREAM_USER_ID", "X_USER_ID"]?.trim(),
                upstreamTimeoutSeconds = parseUpstreamTimeout(values["UPSTREAM_TIMEOUT_SECS"]),
                name = values["INSTANCE_NAME"],
                instanceId = values["INSTANCE_ID"],
                instanceIdFile = base.resolve(values["INSTANCE_ID_FILE"] ?: DEFAULT_INSTANCE_ID_FILE),
            )
        }

        /** Default only when unset; a present value must parse as a positive Long. */
        internal fun parseUpstreamTimeout(raw: String?): Long {
            if (raw == null) return DEFAULT_UPSTREAM_TIMEOUT_SECONDS
            return raw.toLongOrNull()?.takeIf { it >= 1 }
                ?: throw IllegalArgumentException("UPSTREAM_TIMEOUT_SECS must be a positive integer")
        }

        private class Values(
            private vararg val sources: Map<String, String>,
        ) {
            operator fun get(vararg keys: String): String? =
                sources.firstNotNullOfOrNull { source ->
                    keys.firstNotNullOfOrNull { key -> source[key]?.takeIf { it.isNotBlank() } }
                }
        }

        // Looks in K_INFER_HOME, the working directory, then the enclosing project root.
        private fun findFile(
            home: String?,
            workingDirectory: Path,
        ): Path? {
            val start = workingDirectory.toAbsolutePath().normalize()
            val projectRoots =
                generateSequence(start) { it.parent }.filter { Files.isRegularFile(it.resolve("project.yaml")) }
            return (sequenceOf(home?.takeIf { it.isNotBlank() }?.let(Path::of), start) + projectRoots)
                .filterNotNull()
                .map { it.resolve(FILE_NAME) }
                .firstOrNull { Files.isRegularFile(it) }
        }

        private fun readDotEnv(file: Path): Map<String, String> =
            Files
                .readAllLines(file)
                .map { it.trim().removePrefix("export ") }
                .filter { !it.startsWith("#") && it.indexOf('=') > 0 }
                .associate { line ->
                    line.substringBefore('=').trim() to
                        line
                            .substringAfter('=')
                            .trim()
                            .removeSurrounding("\"")
                            .removeSurrounding("'")
                }
    }
}

/** Strips trailing slashes and an accidental `/v1` suffix so LOCAL_BASE is an origin. */
fun normalizeLocalBase(raw: String): String {
    val trimmed = raw.trim().trimEnd('/')
    return if (trimmed.endsWith("/v1", ignoreCase = true)) trimmed.dropLast("/v1".length).trimEnd('/') else trimmed
}
