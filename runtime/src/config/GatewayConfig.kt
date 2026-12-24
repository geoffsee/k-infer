package org.gsio.kkt.runtime

import java.nio.file.Files
import java.nio.file.Path

/**
 * Connection settings for an optional remote inference gateway. Values come from the
 * environment or an untracked `.env.gateway` file and are never exposed by `/settings`.
 */
data class GatewayConfig(
    val baseUrl: String,
    val apiKey: String,
    val model: String = DEFAULT_MODEL,
    val instanceId: String? = null,
    val affinityKey: String? = null,
) {
    override fun toString(): String = "GatewayConfig(model=$model, baseUrl=<redacted>, apiKey=<redacted>)"

    companion object {
        const val DEFAULT_MODEL = "text-medium"
        const val FILE_NAME = ".env.gateway"

        /** Returns null when no gateway URL is configured. Environment values win over the file. */
        fun fromEnv(
            environment: Map<String, String> = System.getenv(),
            workingDirectory: Path = Path.of(System.getProperty("user.dir")),
        ): GatewayConfig? {
            val fileValues = findFile(environment["K_INFER_HOME"], workingDirectory)?.let(::readDotEnv).orEmpty()

            fun value(key: String): String? = environment[key]?.takeIf { it.isNotBlank() } ?: fileValues[key]?.takeIf { it.isNotBlank() }

            return value("GATEWAY_URL")?.let { url ->
                GatewayConfig(
                    baseUrl = url,
                    apiKey = value("GATEWAY_API_KEY").orEmpty(),
                    model = value("GATEWAY_MODEL") ?: DEFAULT_MODEL,
                    instanceId = value("GATEWAY_INSTANCE_ID"),
                    affinityKey = value("GATEWAY_AFFINITY_KEY"),
                )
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
