package org.gsio.kkt.runtime

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.PointerPointer
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_PARAMETER_STRING
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ParameterDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ParameterNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerLoadModel
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerRegisterModelRepository
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerUnloadModel
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerUnregisterModelRepository
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Parameter
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Server
import org.slf4j.LoggerFactory
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.ConcurrentHashMap

/** A loaded model's wire identity, Triton routing name, and inference contract. */
internal class TritonModel(
    val ref: String,
    val nativeName: String,
    config: JsonObject?,
) {
    private val outputs = modelOutputNames(config)
    val supportsChatGeneration = outputs == null || "REPLY" in outputs
    val supportsEmbeddings = outputs?.contains("EMBEDDING") == true
    val supportsRerank = outputs?.contains("SCORE") == true
    val supportsImages = outputs?.contains("IMAGE") == true
    val concurrentGeneration = schedulesConcurrently(config)
    val embeddingInput: String = embeddingInputName(config)
    val automaticMaxTokens = allowsAutomaticMaxTokens(config)
    val generationMutex = Mutex()
    private var useCount = 0
    private var idleSince = System.nanoTime()
    private var retiring = false

    @Synchronized
    fun tryAcquire(): TritonModel? {
        if (retiring) return null
        useCount++
        return this
    }

    @Synchronized
    fun release() {
        if (--useCount == 0) idleSince = System.nanoTime()
    }

    @Synchronized
    fun beginRetirement(
        now: Long,
        idleNanos: Long,
    ): Boolean {
        if (useCount != 0 || now - idleSince < idleNanos) return false
        retiring = true
        return true
    }

    @Synchronized
    fun retryRetirementLater() {
        retiring = false
        idleSince = System.nanoTime()
    }
}

/** Model control calls are serialized per server; inference uses Triton's per-model scheduler. */
internal class TritonModels(
    private val server: TRITONSERVER_Server,
    private val startupRepository: Path,
    primary: TritonModel,
    private val verifyStartupArtifact: () -> Unit,
) {
    private val loading = Mutex()
    private val repositories = mutableMapOf<Path, Map<String, String>>()
    private val loaded = ConcurrentHashMap<String, TritonModel>()
    private val primaryName = primary.nativeName

    @Volatile
    private var startupModel: TritonModel? = primary

    suspend fun acquirePrimary(): TritonModel = startupModel?.tryAcquire() ?: loading.withLock { acquirePrimaryLocked() }

    private fun acquirePrimaryLocked(alreadyVerified: Boolean = false): TritonModel {
        val model =
            startupModel ?: run {
                if (!alreadyVerified) verifyStartupArtifact()
                loadNativeModel(primaryName, primaryName).also { startupModel = it }
            }
        return checkNotNull(model.tryAcquire())
    }

    suspend fun acquire(
        ref: String,
        configuredRepository: Path,
        provision: (String, String?) -> ProvisionedModel?,
    ): TritonModel =
        loaded[ref]?.tryAcquire() ?: loading.withLock {
            loaded[ref]?.tryAcquire()?.let { return@withLock it }
            val (name, version) = requireModelRef(ref)

            val artifact = provision(name, version)
            check(artifact == null || artifact.modelName == name) { "Resolved artifact has the wrong model ID for `$ref`" }
            check(version == null || artifact?.version == version) { "Model version `$ref` is unavailable" }
            currentCoroutineContext().ensureActive()
            val repository = (artifact?.repository ?: configuredRepository).toAbsolutePath().normalize()
            if (repository == startupRepository && name == primaryName) {
                return@withLock acquirePrimaryLocked(alreadyVerified = artifact != null).also { loaded[ref] = it }
            }
            val resolvedRef = artifact?.let { "${it.modelName}@${it.version}" } ?: name
            val model = loaded[resolvedRef] ?: loadModel(repository, name, resolvedRef).also { loaded[resolvedRef] = it }
            loaded[ref] = model
            checkNotNull(model.tryAcquire())
        }

    private fun loadModel(
        repository: Path,
        name: String,
        ref: String,
    ): TritonModel {
        check(Files.isRegularFile(repository.resolve(name).resolve("config.pbtxt"))) {
            "Model `$ref` was not found in the local repository or model store"
        }
        val nativeName =
            if (repository == startupRepository) {
                name
            } else {
                mappedName(repository, name)
            }
        return loadNativeModel(nativeName, ref)
    }

    private fun loadNativeModel(
        nativeName: String,
        ref: String,
    ): TritonModel {
        checkTriton(TRITONSERVER_ServerLoadModel(server, nativeName), "LoadModel(`$ref`)")
        return TritonModel(ref, nativeName, readModelConfig(server, nativeName))
    }

    suspend fun expireIdle(
        idleNanos: Long,
        hasPendingRequests: (String) -> Boolean,
    ) {
        loading.withLock {
            val candidates = (loaded.values + listOfNotNull(startupModel)).distinct()
            for (model in candidates) {
                if (!hasPendingRequests(model.nativeName) && model.beginRetirement(System.nanoTime(), idleNanos)) {
                    unload(model)
                }
            }
        }
    }

    private fun unload(model: TritonModel) {
        try {
            checkTriton(TRITONSERVER_ServerUnloadModel(server, model.nativeName), "UnloadModel(`${model.ref}`)")
        } catch (failure: IllegalStateException) {
            model.retryRetirementLater()
            logger.warn("Could not unload idle model `{}`: {}", model.ref, failure.message)
            return
        }
        if (startupModel === model) startupModel = null
        loaded.entries.removeIf { it.value === model }
    }

    private fun mappedName(
        repository: Path,
        name: String,
    ): String {
        val previous = repositories[repository]
        previous?.get(name)?.let { return it }
        // Unregistering removes the lookup mappings while Triton keeps existing model instances.
        // Extend those mappings with the new directory before attempting another native load.
        val alias = repositoryAlias(repository, name)
        val updated = previous.orEmpty() + (name to alias)
        if (previous != null) {
            checkTriton(
                TRITONSERVER_ServerUnregisterModelRepository(server, repository.toString()),
                "UnregisterModelRepository",
            )
            repositories.remove(repository)
        }
        register(repository, updated)
        repositories[repository] = updated
        return alias
    }

    private fun register(
        repository: Path,
        aliases: Map<String, String>,
    ) {
        val mappings = mutableListOf<TRITONSERVER_Parameter>()
        PointerPointer<TRITONSERVER_Parameter>(aliases.size.toLong()).use { parameters ->
            try {
                for ((name, alias) in aliases) {
                    val mapping = modelMapping(name, alias)
                    mappings.add(mapping)
                    parameters.put(mappings.lastIndex.toLong(), mapping)
                }
                checkTriton(
                    TRITONSERVER_ServerRegisterModelRepository(server, repository.toString(), parameters, mappings.size),
                    "RegisterModelRepository",
                )
            } finally {
                mappings.forEach { TRITONSERVER_ParameterDelete(it) }
            }
        }
    }

    private companion object {
        val logger = LoggerFactory.getLogger(TritonModels::class.java)
    }
}

private fun embeddingInputName(config: JsonObject?): String {
    val inputs = (config?.get("input") as? JsonArray).orEmpty()
    val names = inputs.mapNotNull { ((it as? JsonObject)?.get("name") as? JsonPrimitive)?.content }
    return if ("INPUT" in names && "PROMPT" !in names) "INPUT" else "PROMPT"
}

private fun modelMapping(
    name: String,
    alias: String,
): TRITONSERVER_Parameter = BytePointer(alias).use { value -> TRITONSERVER_ParameterNew(name, TRITONSERVER_PARAMETER_STRING, value) }

internal fun repositoryAlias(
    repository: Path,
    name: String,
): String {
    val key = "${repository.toAbsolutePath().normalize()}\u0000$name"
    return "kinfer_" + sha256(key.encodeToByteArray())
}
