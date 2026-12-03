package org.gsio.kkt.runtime

import aws.sdk.kotlin.runtime.auth.credentials.ProfileCredentialsProvider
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
    private fun tempConfig(body: String): Path =
        Files.createTempFile("model-store", ".properties").also {
            it.toFile().deleteOnExit()
            it.writeText(body)
        }

    private val sample = """
        # comment
        endpoint = http://store.example:9000
        region = eu-west-1
        bucket = weights
        profile = reader
    """.trimIndent()

    @Test
    fun loadsEveryValueFromTheFile() {
        val config = ModelStoreConfig.load(tempConfig(sample))
        assertEquals(ModelStoreConfig("http://store.example:9000", "eu-west-1", "weights", "reader"), config)
    }

    @Test
    fun pathComesFromEnvironment() {
        val path = tempConfig(sample)
        val config = ModelStoreConfig.fromEnv(mapOf(ModelStoreConfig.PATH_ENV to path.toString()))
        assertEquals("weights", config?.bucket)
    }

    @Test
    fun missingDefaultFileMeansNotConfigured() {
        val home = Files.createTempDirectory("xdg")
        assertNull(ModelStoreConfig.fromEnv(mapOf("XDG_CONFIG_HOME" to home.toString())))
        assertEquals(home.resolve("k-infer/model-store.properties"),
            ModelStoreConfig.defaultPath(mapOf("XDG_CONFIG_HOME" to home.toString())))
    }

    @Test
    fun explicitPathMustExist() {
        assertFailsWith<IllegalArgumentException> {
            ModelStoreConfig.fromEnv(mapOf(ModelStoreConfig.PATH_ENV to "/nonexistent/model-store.properties"))
        }
    }

    @Test
    fun missingKeyIsRejected() {
        val error = assertFailsWith<IllegalArgumentException> {
            ModelStoreConfig.load(tempConfig(sample.lines().filterNot { it.startsWith("bucket") }.joinToString("\n")))
        }
        assertTrue("'bucket'" in error.message.orEmpty())
    }

    @Test
    fun clientUsesPathStyleAndOnlyTheConfiguredProfile() {
        val config = ModelStoreConfig.load(tempConfig(sample))
        val client = config.createClient()
        try {
            assertEquals(config.endpointUrl, client.config.endpointUrl.toString())
            assertEquals(config.region, client.config.region)
            assertTrue(client.config.forcePathStyle)
            val credentials = assertIs<ProfileCredentialsProvider>(client.config.credentialsProvider)
            assertEquals(config.profileName, credentials.profileName)
            assertEquals(config.region, credentials.region)
        } finally {
            client.close()
        }
    }
}
