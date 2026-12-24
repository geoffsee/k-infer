package org.gsio.kkt.runtime

import java.nio.file.Files
import kotlin.io.path.createTempDirectory
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull

class GatewayTest {
    @Test
    fun loadsFileAndLetsEnvironmentWin() {
        val directory = createTempDirectory()
        val file = directory.resolve(GatewayConfig.FILE_NAME)
        file.writeText("# local\nGATEWAY_URL=\"https://gateway.example.com\"\nGATEWAY_API_KEY=file-key\n")
        try {
            val config = checkNotNull(GatewayConfig.fromEnv(mapOf("GATEWAY_API_KEY" to "env-key"), directory))

            assertEquals("https://gateway.example.com", config.baseUrl)
            assertEquals("env-key", config.apiKey)
            assertEquals(GatewayConfig.DEFAULT_MODEL, config.model)
            assertFalse("env-key" in config.toString())
            assertFalse("example.com" in config.toString())
        } finally {
            Files.delete(file)
            Files.delete(directory)
        }
    }

    @Test
    fun isDisabledWithoutUrl() {
        val directory = createTempDirectory()
        try {
            assertNull(GatewayConfig.fromEnv(emptyMap(), directory))
        } finally {
            Files.delete(directory)
        }
    }

    @Test
    fun gatewayBackendIsOptIn() {
        val gateway = GatewayConfig("http://localhost:8080", "")

        fun resolve(preferred: PreferredBackend): ChatBackend {
            val config = RuntimeConfig(null, null, preferred, "", null, null, gateway = gateway)
            return ChatBackend.resolve(config.snapshot(), metalAvailable = false, gatewayAvailable = true)
        }

        assertEquals(ChatBackend.Gateway, resolve(PreferredBackend.parse("gateway")))
        assertEquals(ChatBackend.Echo, resolve(PreferredBackend.Auto))
    }
}
