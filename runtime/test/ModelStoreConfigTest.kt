package org.gsio.kkt.runtime

import aws.sdk.kotlin.runtime.auth.credentials.ProfileCredentialsProvider
import aws.sdk.kotlin.runtime.auth.credentials.StaticCredentialsProvider
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ModelStoreConfigTest {
    private fun tempConfig(
        body: String,
        directory: Path? = null,
    ): Path {
        val file =
            if (directory != null) {
                Files.createDirectories(directory).resolve("model-store.properties")
            } else {
                Files.createTempFile("model-store", ".properties")
            }
        file.toFile().deleteOnExit()
        file.writeText(body.trimIndent())
        return file
    }

    private val sample = """
        endpoint = http://store.example:9000
        region = eu-west-1
        bucket = weights
        credential-mode = profile-file
        credential-path = aws-credentials
        credential-profile = reader
    """

    @Test
    fun loadsEveryValueFromTheFile() {
        val dir = Files.createTempDirectory("model-store-cfg")
        dir.resolve("aws-credentials").writeText("[reader]\naws_access_key_id = k\naws_secret_access_key = s\n")
        val config = ModelStoreConfig.load(tempConfig(sample, dir))
        assertEquals(
            ModelStoreConfig(
                "http://store.example:9000",
                "eu-west-1",
                "weights",
                CredentialMode.ProfileFile,
                dir.resolve("aws-credentials"),
                "reader",
            ),
            config,
        )
        assertEquals("models", config.prefix)
    }

    @Test
    fun environmentModeNeedsNoCredentialFile() {
        val config =
            ModelStoreConfig.load(
                tempConfig(
                    """
            endpoint = http://store.example:9000
            region = eu-west-1
            bucket = weights
            credential-mode = environment
        """,
                ),
            )
        assertEquals(CredentialMode.Environment, config.credentialMode)
        assertNull(config.credentialPath)
    }

    @Test
    fun pathComesFromEnvironment() {
        val dir = Files.createTempDirectory("model-store-cfg")
        dir.resolve("aws-credentials").writeText("[reader]\naws_access_key_id = k\naws_secret_access_key = s\n")
        val path = tempConfig(sample, dir)
        val config = ModelStoreConfig.fromEnv(mapOf(ModelStoreConfig.PATH_ENV to path.toString()))
        assertEquals("weights", config?.bucket)
    }

    @Test
    fun missingDefaultFileMeansNotConfigured() {
        val home = Files.createTempDirectory("xdg")
        assertNull(ModelStoreConfig.fromEnv(mapOf("XDG_CONFIG_HOME" to home.toString())))
        assertEquals(
            home.resolve("k-infer/model-store.properties"),
            ModelStoreConfig.defaultPath(mapOf("XDG_CONFIG_HOME" to home.toString())),
        )
    }

    @Test
    fun explicitPathMustExist() {
        assertFailsWith<IllegalArgumentException> {
            ModelStoreConfig.fromEnv(mapOf(ModelStoreConfig.PATH_ENV to "/nonexistent/model-store.properties"))
        }
    }

    @Test
    fun missingKeyIsRejected() {
        val error =
            assertFailsWith<IllegalArgumentException> {
                ModelStoreConfig.load(tempConfig(sample.lines().filterNot { it.trim().startsWith("bucket") }.joinToString("\n")))
            }
        assertTrue("'bucket'" in error.message.orEmpty())
    }

    @Test
    fun legacyProfileKeyIsRejectedWithMigrationHint() {
        val error =
            assertFailsWith<IllegalArgumentException> {
                ModelStoreConfig.load(
                    tempConfig(
                        """
                endpoint = http://store.example:9000
                region = eu-west-1
                bucket = weights
                profile = reader
            """,
                    ),
                )
            }
        assertTrue("credential-mode = profile-file" in error.message.orEmpty(), error.message)
    }

    @Test
    fun unknownKeysAreRejected() {
        val error =
            assertFailsWith<IllegalArgumentException> {
                ModelStoreConfig.load(tempConfig(sample + "\naccess-key = nope"))
            }
        assertTrue("access-key" in error.message.orEmpty(), error.message)
    }

    @Test
    fun credentialPathIsRejectedOutsideProfileMode() {
        val error =
            assertFailsWith<IllegalArgumentException> {
                ModelStoreConfig.load(
                    tempConfig(
                        """
                endpoint = http://store.example:9000
                region = eu-west-1
                bucket = weights
                credential-mode = environment
                credential-path = aws-credentials
            """,
                    ),
                )
            }
        assertTrue("credential-path" in error.message.orEmpty(), error.message)
    }

    @Test
    fun unknownModeIsRejected() {
        val error =
            assertFailsWith<IllegalArgumentException> {
                ModelStoreConfig.load(
                    tempConfig(
                        """
                endpoint = http://store.example:9000
                region = eu-west-1
                bucket = weights
                credential-mode = default-chain
            """,
                    ),
                )
            }
        assertTrue("credential-mode" in error.message.orEmpty(), error.message)
    }

    @Test
    fun relativeCredentialPathResolvesAgainstConfigDirectoryAndTildeExpands() {
        val dir = Files.createTempDirectory("model-store-cfg")
        dir.resolve("aws-credentials").writeText("[reader]\naws_access_key_id = k\naws_secret_access_key = s\n")
        val relative = ModelStoreConfig.load(tempConfig(sample, dir))
        assertEquals(dir.resolve("aws-credentials"), relative.credentialPath)

        val home = Files.createTempDirectory("model-store-home")
        val tilde =
            ModelStoreConfig.load(
                tempConfig(sample.replace("credential-path = aws-credentials", "credential-path = ~/creds"), dir),
                mapOf("HOME" to home.toString()),
            )
        assertEquals(home.resolve("creds"), tilde.credentialPath)
    }

    @Test
    fun missingProfileFileFailsAtClientCreation() {
        val dir = Files.createTempDirectory("model-store-cfg")
        val config = ModelStoreConfig.load(tempConfig(sample, dir))
        val error = assertFailsWith<IllegalArgumentException> { config.createClient(emptyMap()) }
        assertTrue("credential file" in error.message.orEmpty(), error.message)
    }

    @Test
    fun environmentModeRequiresBothVariables() {
        val config =
            ModelStoreConfig.load(
                tempConfig(
                    """
            endpoint = http://store.example:9000
            region = eu-west-1
            bucket = weights
            credential-mode = environment
        """,
                ),
            )
        val error =
            assertFailsWith<IllegalArgumentException> {
                config.createClient(mapOf("AWS_ACCESS_KEY_ID" to "only-id"))
            }
        assertTrue("AWS_ACCESS_KEY_ID" in error.message.orEmpty(), error.message)
    }

    @Test
    fun clientUsesPathStyleAndOnlyTheConfiguredProfile() {
        val dir = Files.createTempDirectory("model-store-cfg")
        dir.resolve("aws-credentials").writeText("[reader]\naws_access_key_id = k\naws_secret_access_key = s\n")
        val config = ModelStoreConfig.load(tempConfig(sample, dir))
        val client = config.createClient()
        try {
            assertEquals(config.endpointUrl, client.config.endpointUrl.toString())
            assertEquals(config.region, client.config.region)
            assertTrue(client.config.forcePathStyle)
            val credentials = assertIs<ProfileCredentialsProvider>(client.config.credentialsProvider)
            assertEquals("reader", credentials.profileName)
            assertEquals(config.region, credentials.region)
        } finally {
            client.close()
        }
    }

    @Test
    fun environmentClientUsesOnlyInjectedVariables() {
        val config =
            ModelStoreConfig.load(
                tempConfig(
                    """
            endpoint = http://store.example:9000
            region = eu-west-1
            bucket = weights
            credential-mode = environment
        """,
                ),
            )
        val client =
            config.createClient(
                mapOf("AWS_ACCESS_KEY_ID" to "id", "AWS_SECRET_ACCESS_KEY" to "secret", "AWS_SESSION_TOKEN" to "tok"),
            )
        try {
            val credentials = assertIs<StaticCredentialsProvider>(client.config.credentialsProvider)
            assertEquals("id", credentials.credentials.accessKeyId)
            assertEquals("secret", credentials.credentials.secretAccessKey)
            assertEquals("tok", credentials.credentials.sessionToken)
        } finally {
            client.close()
        }
    }
}
