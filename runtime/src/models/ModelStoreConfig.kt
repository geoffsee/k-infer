package org.gsio.kkt.runtime

import aws.sdk.kotlin.runtime.InternalSdkApi
import aws.sdk.kotlin.runtime.auth.credentials.ProfileCredentialsProvider
import aws.sdk.kotlin.runtime.auth.credentials.StaticCredentialsProvider
import aws.sdk.kotlin.runtime.config.profile.AwsConfigurationSource
import aws.sdk.kotlin.services.s3.S3Client
import aws.sdk.kotlin.services.s3.auth.S3AuthSchemeParameters
import aws.sdk.kotlin.services.s3.auth.S3AuthSchemeProvider
import aws.smithy.kotlin.runtime.auth.AuthOption
import aws.smithy.kotlin.runtime.auth.AuthSchemeId
import aws.smithy.kotlin.runtime.auth.awscredentials.Credentials
import aws.smithy.kotlin.runtime.auth.awscredentials.CredentialsProvider
import aws.smithy.kotlin.runtime.collections.Attributes
import aws.smithy.kotlin.runtime.http.auth.AnonymousAuthScheme
import aws.smithy.kotlin.runtime.net.url.Url
import java.nio.file.Files
import java.nio.file.Path
import java.util.Properties

/** How the model-store S3 client authenticates. There is never a fallback between modes. */
enum class CredentialMode(
    val wireName: String,
) {
    /** Named profile from an explicit AWS shared-credentials-format file. */
    ProfileFile("profile-file"),

    /** `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and optional `AWS_SESSION_TOKEN` only. */
    Environment("environment"),

    /** Unsigned requests for public buckets. */
    Anonymous("anonymous"),
    ;

    companion object {
        fun parse(raw: String): CredentialMode =
            entries.firstOrNull { it.wireName == raw }
                ?: throw IllegalArgumentException(
                    "Unknown credential-mode '$raw'. Use one of: ${entries.joinToString { it.wireName }}",
                )
    }
}

/** S3 model source. Triton still loads materialized local files; it never sees this config. */
data class ModelStoreConfig(
    val endpointUrl: String,
    val region: String,
    val bucket: String,
    val credentialMode: CredentialMode,
    /** Absolute credentials file, only for [CredentialMode.ProfileFile]. */
    val credentialPath: Path? = null,
    /** Profile inside [credentialPath], only for [CredentialMode.ProfileFile]. */
    val credentialProfile: String? = null,
    /** Key prefix holding `model-store.json` and per-model artifacts. Empty means bucket root. */
    val prefix: String = DEFAULT_PREFIX,
) {
    init {
        when (credentialMode) {
            CredentialMode.ProfileFile -> {
                requireNotNull(credentialPath) { "credential-mode=profile-file requires credential-path" }
                require(credentialPath.isAbsolute) { "credential-path must be resolved to an absolute path" }
            }

            else -> {
                require(credentialPath == null && credentialProfile == null) {
                    "credential-path/credential-profile are only valid with credential-mode=profile-file"
                }
            }
        }
        require(prefix.isEmpty() || prefix.split('/').all(::isSafeModelSegment)) { "Unsafe model-store prefix: $prefix" }
    }

    val profileName: String? get() = if (credentialMode == CredentialMode.ProfileFile) credentialProfile ?: "default" else null

    /**
     * The caller owns and must close this client. Profile files are checked here; credentials
     * themselves are resolved per request. [environment] is only read in environment mode.
     */
    @OptIn(InternalSdkApi::class)
    fun createClient(environment: Map<String, String> = System.getenv()): S3Client {
        val provider: CredentialsProvider =
            when (credentialMode) {
                CredentialMode.ProfileFile -> {
                    val file = credentialPath!!
                    require(Files.isRegularFile(file)) { "Model store credential file not found: $file" }
                    // Both shared-config paths point at the explicit file so no ~/.aws file is consulted.
                    ProfileCredentialsProvider(
                        profileName = profileName,
                        region = region,
                        configurationSource = AwsConfigurationSource(profileName!!, file.toString(), file.toString()),
                    )
                }

                CredentialMode.Environment -> {
                    environmentCredentials(environment)
                }

                CredentialMode.Anonymous -> {
                    NoCredentialsProvider
                }
            }
        return S3Client {
            endpointUrl = Url.parse(this@ModelStoreConfig.endpointUrl)
            region = this@ModelStoreConfig.region
            forcePathStyle = true
            credentialsProvider = provider
            if (credentialMode == CredentialMode.Anonymous) {
                // S3's modeled auth options never include anonymous; select it explicitly.
                authSchemes = listOf(AnonymousAuthScheme)
                authSchemeProvider = AnonymousOnly
            }
        }
    }

    private object AnonymousOnly : S3AuthSchemeProvider {
        override suspend fun resolveAuthScheme(params: S3AuthSchemeParameters): List<AuthOption> =
            listOf(AuthOption(AuthSchemeId.Anonymous))
    }

    /** Guards anonymous mode against any signing path that would otherwise try a default chain. */
    private object NoCredentialsProvider : CredentialsProvider {
        override suspend fun resolve(attributes: Attributes): Credentials =
            throw IllegalStateException("credential-mode=anonymous never resolves credentials")
    }

    companion object {
        const val PATH_ENV = "K_INFER_MODEL_STORE_CONFIG"
        const val DEFAULT_PREFIX = "models"

        fun environmentCredentials(environment: Map<String, String>): StaticCredentialsProvider {
            fun value(key: String) = environment[key]?.trim()?.takeIf { it.isNotEmpty() }
            val id = value("AWS_ACCESS_KEY_ID")
            val secret = value("AWS_SECRET_ACCESS_KEY")
            require(id != null && secret != null) {
                "credential-mode=environment requires AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
            }
            return StaticCredentialsProvider {
                accessKeyId = id
                secretAccessKey = secret
                sessionToken = value("AWS_SESSION_TOKEN")
            }
        }

        fun defaultPath(environment: Map<String, String> = System.getenv()): Path {
            val configHome =
                environment["XDG_CONFIG_HOME"]?.takeIf { it.isNotBlank() }
                    ?: "${home(environment)}/.config"
            return Path.of(configHome, "k-infer", "model-store.properties")
        }

        /**
         * Reads the file named by [PATH_ENV], or [defaultPath]. Returns null when the default file
         * is absent; an explicitly named file must exist.
         */
        fun fromEnv(environment: Map<String, String> = System.getenv()): ModelStoreConfig? {
            val explicit = environment[PATH_ENV]?.trim()?.takeIf { it.isNotEmpty() }
            if (explicit != null) return load(Path.of(explicit), environment)
            val path = defaultPath(environment)
            return if (Files.exists(path)) load(path, environment) else null
        }

        fun load(
            path: Path,
            environment: Map<String, String> = System.getenv(),
        ): ModelStoreConfig {
            require(Files.isRegularFile(path)) { "Model store config not found: $path" }
            val properties = Properties()
            Files.newBufferedReader(path).use(properties::load)

            fun optional(key: String): String? = properties.getProperty(key)?.trim()?.takeIf { it.isNotEmpty() }

            fun required(key: String): String =
                optional(key) ?: throw IllegalArgumentException("Model store config $path is missing '$key'")
            require(optional("profile") == null) {
                "Model store config $path uses the removed 'profile' key. Set credential-mode = profile-file, " +
                    "credential-path = <credentials file>, and credential-profile = <name>."
            }
            val known = setOf("endpoint", "region", "bucket", "prefix", "credential-mode", "credential-path", "credential-profile")
            val unknown = properties.stringPropertyNames() - known
            require(unknown.isEmpty()) { "Model store config $path has unknown keys: ${unknown.sorted()}" }
            val base = path.toAbsolutePath().normalize().parent
            return try {
                ModelStoreConfig(
                    endpointUrl = required("endpoint"),
                    region = required("region"),
                    bucket = required("bucket"),
                    credentialMode = CredentialMode.parse(required("credential-mode")),
                    credentialPath = optional("credential-path")?.let { resolvePath(it, base, environment) },
                    credentialProfile = optional("credential-profile"),
                    prefix = (properties.getProperty("prefix") ?: DEFAULT_PREFIX).trim().trim('/'),
                )
            } catch (e: IllegalArgumentException) {
                throw IllegalArgumentException("Model store config $path: ${e.message}", e)
            }
        }

        internal fun resolvePath(
            raw: String,
            base: Path,
            environment: Map<String, String>,
        ): Path {
            val expanded =
                when {
                    raw == "~" || raw == "\$HOME" -> home(environment)
                    raw.startsWith("~/") -> home(environment) + raw.substring(1)
                    raw.startsWith("\$HOME/") -> home(environment) + raw.substring(5)
                    else -> raw
                }
            val path = Path.of(expanded)
            return (if (path.isAbsolute) path else base.resolve(path)).normalize()
        }

        private fun home(environment: Map<String, String>): String =
            environment["HOME"]?.takeIf { it.isNotBlank() } ?: System.getProperty("user.home")
    }
}
