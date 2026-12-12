package org.gsio.kkt.runtime

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.JsonObject
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.PointerPointer
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_PARAMETER_STRING
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ParameterDelete
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ParameterNew
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerLoadModel
import org.bytedeco.tritonserver.global.tritonserver.TRITONSERVER_ServerRegisterModelRepository
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Parameter
import org.bytedeco.tritonserver.tritonserver.TRITONSERVER_Server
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
    val supportsImages = outputs?.contains("IMAGE") == true
    val concurrentGeneration = schedulesConcurrently(config)
    val automaticMaxTokens = allowsAutomaticMaxTokens(config)
    val generationMutex = Mutex()
}

/** Model control calls are serialized per server; inference uses Triton's per-model scheduler. */
internal class TritonModels(
    private val server: TRITONSERVER_Server,
    private val startupRepository: Path,
    private val primary: TritonModel,
) {
    private val loading = Mutex()
    private val repositories = mutableMapOf<Path, Map<String, String>>()
    private val loaded = ConcurrentHashMap<String, TritonModel>()

    suspend fun load(
        ref: String,
        configuredRepository: Path,
        provision: (String, String?) -> ProvisionedModel?,
    ): TritonModel =
        loaded[ref] ?: loading.withLock {
            loaded[ref]?.let { return@withLock it }
            val (name, version) = splitModelRef(ref)
            requireSafeModelSegment("id", name)
            if (ref != name) requireSafeModelSegment("version", version.orEmpty())

            val artifact = provision(name, version)
            check(artifact == null || artifact.modelName == name) { "Resolved artifact has the wrong model ID for `$ref`" }
            check(version == null || artifact?.version == version) { "Model version `$ref` is unavailable" }
            currentCoroutineContext().ensureActive()
            val repository = (artifact?.repository ?: configuredRepository).toAbsolutePath().normalize()
            val resolvedRef = artifact?.let { "${it.modelName}@${it.version}" } ?: name
            val model =
                loaded[resolvedRef] ?: loadModel(repository, name, resolvedRef).also { loaded[resolvedRef] = it }
            loaded[ref] = model
            model
        }

    private fun loadModel(
        repository: Path,
        name: String,
        ref: String,
    ): TritonModel {
        if (repository == startupRepository && name == primary.nativeName) return primary
        check(Files.isRegularFile(repository.resolve(name).resolve("config.pbtxt"))) {
            "Model `$ref` was not found in the local repository or model store"
        }
        val nativeName =
            if (repository == startupRepository) {
                name
            } else {
                repositories.getOrPut(repository) { register(repository) }.getValue(name)
            }
        checkTriton(TRITONSERVER_ServerLoadModel(server, nativeName), "LoadModel(`$ref`)")
        return TritonModel(ref, nativeName, readModelConfig(server, nativeName))
    }

    private fun register(repository: Path): Map<String, String> {
        // Distinct artifact versions can have the same directory name. Use a stable
        // internal name for each repository/model pair and keep that name out of API responses.
        val names =
            Files.list(repository).use { directories ->
                directories
                    .filter { Files.isRegularFile(it.resolve("config.pbtxt")) }
                    .map { it.fileName.toString() }
                    .toList()
            }
        val aliases = names.map { name -> name to repositoryAlias(repository, name) }.toMap()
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
        return aliases
    }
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
