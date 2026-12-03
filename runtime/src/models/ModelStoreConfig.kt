package org.gsio.kkt.runtime

import aws.sdk.kotlin.runtime.auth.credentials.ProfileCredentialsProvider
import aws.sdk.kotlin.services.s3.S3Client
import aws.smithy.kotlin.runtime.net.url.Url
import java.nio.file.Files
import java.nio.file.Path
import java.util.Properties

/** S3 model source. Triton still loads backend-specific files from a local repository. */
data class ModelStoreConfig(
    val endpointUrl: String,
    val region: String,
    val bucket: String,
    val profileName: String,
) {
    /** The caller owns this client. Credentials are resolved only when making requests. */
    fun createClient(): S3Client = S3Client {
        endpointUrl = Url.parse(this@ModelStoreConfig.endpointUrl)
        region = this@ModelStoreConfig.region
        forcePathStyle = true
        // Use the configured profile, never an unrelated environment key or IMDS fallback.
        credentialsProvider = ProfileCredentialsProvider(
            profileName = this@ModelStoreConfig.profileName,
            region = this@ModelStoreConfig.region,
        )
    }

    companion object {
        const val PATH_ENV = "K_INFER_MODEL_STORE_CONFIG"

        fun defaultPath(environment: Map<String, String> = System.getenv()): Path {
            val configHome = environment["XDG_CONFIG_HOME"]?.takeIf { it.isNotBlank() }
                ?: "${System.getProperty("user.home")}/.config"
            return Path.of(configHome, "k-infer", "model-store.properties")
        }

        /**
         * Reads the file named by [PATH_ENV], or [defaultPath]. Returns null when the default file
         * is absent; an explicitly named file must exist.
         */
        fun fromEnv(environment: Map<String, String> = System.getenv()): ModelStoreConfig? {
            val explicit = environment[PATH_ENV]?.trim()?.takeIf { it.isNotEmpty() }
            if (explicit != null) return load(Path.of(explicit))
            val path = defaultPath(environment)
            return if (Files.exists(path)) load(path) else null
        }

        fun load(path: Path): ModelStoreConfig {
            require(Files.isRegularFile(path)) { "Model store config not found: $path" }
            val properties = Properties()
            Files.newBufferedReader(path).use(properties::load)
            fun required(key: String): String =
                properties.getProperty(key)?.trim()?.takeIf { it.isNotEmpty() }
                    ?: throw IllegalArgumentException("Model store config $path is missing '$key'")
            return ModelStoreConfig(
                endpointUrl = required("endpoint"),
                region = required("region"),
                bucket = required("bucket"),
                profileName = required("profile"),
            )
        }
    }
}
