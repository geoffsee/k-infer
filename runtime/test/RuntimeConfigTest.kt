package org.gsio.kkt.runtime

import org.gsio.kkt.GenerationMetrics
import org.gsio.kkt.RuntimeSettingsRequest
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RuntimeConfigTest {
    @Test
    fun backendAliasesAndWireNamesRoundTrip() {
        PreferredBackend.entries.forEach { assertEquals(it, PreferredBackend.parse(" ${it.wireName().uppercase()} ")) }
        listOf(null, "", "unknown").forEach { assertEquals(PreferredBackend.Auto, PreferredBackend.parse(it)) }
        listOf("metal", "local").forEach { assertEquals(PreferredBackend.TritonMetal, PreferredBackend.parse(it)) }
    }

    @Test
    fun initializationAndSettingsPreserveOrClearKeys() {
        val config = RuntimeConfig(" ", "", PreferredBackend.Echo, "one", " ", "")
        assertNull(config.snapshot().openAiApiKey)
        assertNull(config.snapshot().groqApiKey)
        assertNull(config.snapshot().modelRepositoryPath)
        assertNull(config.snapshot().modelVersion)
        assertEquals(Path.of("models").toAbsolutePath().normalize(), config.modelRoot())
        val applied =
            config.apply(
                RuntimeSettingsRequest(
                    openAiApiKey = " open ",
                    groqApiKey = " groq ",
                    preferredBackend = "groq",
                    modelName = "two",
                    modelRepositoryPath = " model-dir/../models-two ",
                    modelVersion = " v2 ",
                ),
            )
        assertEquals("open", applied.openAiApiKey)
        assertEquals("groq", applied.groqApiKey)
        assertEquals(PreferredBackend.Groq, applied.preferredBackend)
        assertEquals("two", applied.modelName)
        assertEquals("v2", applied.modelVersion)
        assertEquals(Path.of("models-two").toAbsolutePath().normalize(), config.modelRoot())
        assertEquals(applied, config.apply(RuntimeSettingsRequest(openAiApiKey = " ", groqApiKey = "", modelName = "")))
        val cleared = config.apply(RuntimeSettingsRequest(clearOpenAiKey = true, clearGroqKey = true, openAiApiKey = "ignored"))
        assertNull(cleared.openAiApiKey)
        assertNull(cleared.groqApiKey)
        val metrics = GenerationMetrics(promptTokens = 3)
        config.lastMetrics = metrics
        assertEquals(metrics, config.lastMetrics)
    }

    @Test
    fun listsModelsAndInfersCapabilitiesFromBothConfigShapes() {
        val root = Files.createTempDirectory("runtime-config")
        try {
            val config = RuntimeConfig(initialBackend = PreferredBackend.Echo, initialModelRepositoryPath = root.toString())
            assertEquals(emptyList(), config.availableModels(root.resolve("missing")))
            Files.writeString(root.resolve("not-directory"), "")
            Files.createDirectory(root.resolve("no-config"))
            val cases = mapOf("a" to "embed", "b" to "image", "c" to "chat")
            cases.forEach { (name, task) ->
                val dir = Files.createDirectory(root.resolve(name))
                Files.writeString(dir.resolve("config.pbtxt"), """parameters { key: "task" value: { string_value: "$task" } }""")
            }
            val alternate = Files.createDirectory(root.resolve("d"))
            Files.writeString(alternate.resolve("config.pbtxt"), """key: "task" value: { string_value: "EMBEDDINGS" }""")
            assertEquals(listOf("a", "b", "c", "d"), config.availableModels())
            cases.forEach { (name, task) -> assertEquals(task, config.modelCapability(name)) }
            assertEquals("embed", config.modelCapability("d"))
            Files.writeString(alternate.resolve("config.pbtxt"), """parameters { key: "task" value: { string_value: "rerank" } }""")
            assertEquals("rerank", config.modelCapability("d"))
            assertEquals("chat", config.modelCapability("missing"))
            Files.writeString(alternate.resolve("config.pbtxt"), "not a task parameter")
            assertEquals("chat", config.modelCapability("d"))
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun requiresTokenizerAndRecognizesSingleOrShardedWeights() {
        val root = Files.createTempDirectory("weights")
        try {
            val config =
                RuntimeConfig(
                    initialBackend = PreferredBackend.Echo,
                    initialModelName = "tiny",
                    initialModelRepositoryPath = root.toString(),
                )
            assertFalse(config.hasModelWeights())
            val version = Files.createDirectories(root.resolve("tiny/1"))
            assertFalse(config.hasModelWeights())
            Files.writeString(version.resolve("tokenizer.json"), "{}")
            assertFalse(config.hasModelWeights())
            Files.writeString(version.resolve("shard-01.safetensors"), "")
            assertTrue(config.hasModelWeights())
            Files.writeString(version.resolve("model.safetensors"), "")
            assertTrue(config.hasModelWeights())
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun recognizesGgufWeightsWithoutASeparateTokenizerFile() {
        val root = Files.createTempDirectory("gguf-weights")
        try {
            val config =
                RuntimeConfig(
                    initialBackend = PreferredBackend.Echo,
                    initialModelName = "embed",
                    initialModelRepositoryPath = root.toString(),
                )
            val version = Files.createDirectories(root.resolve("embed/1"))
            assertFalse(config.hasModelWeights())
            Files.write(version.resolve("model.gguf"), byteArrayOf(1, 2, 3))
            assertTrue(config.hasModelWeights())
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun cloudAndEchoNeverProvisionNativeBackend() {
        for (backend in listOf(PreferredBackend.OpenAI, PreferredBackend.Groq, PreferredBackend.Echo)) {
            assertFalse(RuntimeConfig(initialBackend = backend).hasMetalBackend())
        }
    }

    @Test
    fun appleSiliconDetectionUsesOsAndArchitecture() {
        val os = System.getProperty("os.name")
        val arch = System.getProperty("os.arch")
        try {
            val config = RuntimeConfig(initialBackend = PreferredBackend.Echo)
            for ((system, cpu, expected) in listOf(
                Triple("Mac OS X", "aarch64", true),
                Triple("macOS", "arm64", true),
                Triple("Mac OS X", "x86_64", false),
                Triple("Linux", "aarch64", false),
            )) {
                System.setProperty("os.name", system)
                System.setProperty("os.arch", cpu)
                assertEquals(expected, config.isAppleSilicon())
            }
        } finally {
            System.setProperty("os.name", os)
            System.setProperty("os.arch", arch)
        }
    }
}
