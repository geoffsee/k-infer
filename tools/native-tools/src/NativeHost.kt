package org.gsio.kinfer.nativetools

import java.nio.file.Path

private val ELF_ORIGIN = Regex("\\\$ORIGIN(?:/[^:]+)?")

class NativeClosure(
    val infos: Map<Path, BinaryInfo>,
    val shipped: Map<String, Path>,
)

/** Host tool access (otool/readelf/patchelf/install_name_tool/codesign/cmake), replaceable in tests. */
class NativeHost(
    val run: (List<String>) -> String = ::runProcess,
    inspect: ((Path, String) -> BinaryInfo)? = null,
) {
    val inspect: (Path, String) -> BinaryInfo = inspect ?: { path, target -> inspectBinary(path, target, run) }

    fun closure(
        files: List<Path>,
        target: String,
        baseline: String,
    ): NativeClosure {
        val infos = LinkedHashMap<Path, BinaryInfo>()
        files.forEach { infos[it] = inspect(it, target) }
        val shipped = LinkedHashMap<String, Path>()
        for (path in files) {
            val name = path.fileName.toString()
            if (name in shipped) fail("Ambiguous native soname: $name")
            shipped[name] = path
        }
        for ((path, info) in infos) {
            checkAbi(info, baseline, path)
            info.dependencies.firstOrNull { !external(it, target) && baseName(it) !in shipped }?.let {
                fail("Unresolved native dependency $it required by ${path.fileName}; add a pinned artifact and license evidence")
            }
        }
        return NativeClosure(infos, shipped)
    }

    fun relocate(
        path: Path,
        target: String,
        info: BinaryInfo,
        shipped: Map<String, Path>,
    ) {
        if (target == MACOS_METAL) relocateMachO(path, info, shipped) else relocateElf(path, info)
    }

    private fun relocateMachO(
        path: Path,
        info: BinaryInfo,
        shipped: Map<String, Path>,
    ) {
        val file = path.toString()
        if ("LC_CODE_SIGNATURE" in run(listOf("otool", "-l", file))) run(listOf("codesign", "--remove-signature", file))
        for (dependency in info.dependencies.filterNot { external(it, MACOS_METAL) }) {
            val relative = path.parent.relativize(shipped.getValue(baseName(dependency)))
            run(listOf("install_name_tool", "-change", dependency, "@loader_path/$relative", file))
        }
        for (rpath in info.rpaths.toSet()) run(listOf("install_name_tool", "-delete_rpath", rpath, file))
        if (info.ids.isNotEmpty()) run(listOf("install_name_tool", "-id", "@rpath/${path.fileName}", file))
        run(listOf("codesign", "--force", "--sign", "-", file))
        run(listOf("codesign", "--verify", "--strict", file))
    }

    private fun relocateElf(
        path: Path,
        info: BinaryInfo,
    ) {
        val file = path.toString()
        for (dependency in info.dependencies.filter { !external(it, LINUX_CUDA) && "/" in it }) {
            run(listOf("patchelf", "--replace-needed", dependency, baseName(dependency), file))
        }
        // All redistributable libraries live under lib/. Backends are two levels below it.
        val lib =
            when {
                path.parent.fileName.toString() == "bin" -> {
                    "../lib"
                }

                path.any { it.toString() == "backends" } -> {
                    path.parent
                        .relativize(
                            path.parent.parent.parent
                                .resolve("lib"),
                        ).toString()
                }

                else -> {
                    "."
                }
            }
        run(listOf("patchelf", "--set-rpath", "\$ORIGIN:\$ORIGIN/$lib", file))
    }

    fun validateRelocated(
        files: List<Path>,
        target: String,
        baseline: String,
    ) {
        val closure = closure(files, target, baseline)
        for ((path, info) in closure.infos) {
            info.dependencies.filterNot { external(it, target) }.forEach { validateDependency(path, it, target, closure.shipped) }
            if (info.ids.any { !it.startsWith("@loader_path") && !it.startsWith("@rpath") }) fail("Absolute Mach-O install ID: $path")
            for (rpath in info.rpaths) {
                val valid =
                    if (target == LINUX_CUDA) rpath.split(":").all(ELF_ORIGIN::matches) else rpath.startsWith("@loader_path/")
                if (!valid) fail("Non-relocatable rpath: $rpath")
            }
            if (target == LINUX_CUDA) validateElfSearch(path, info, closure.shipped)
        }
    }

    private fun validateDependency(
        path: Path,
        dependency: String,
        target: String,
        shipped: Map<String, Path>,
    ) {
        if (target == MACOS_METAL) {
            val relocatable =
                dependency.startsWith("@loader_path/") &&
                    resolveLoose(path.parent.resolve(dependency.removePrefix("@loader_path/"))) ==
                    resolveLoose(shipped.getValue(baseName(dependency)))
            if (!relocatable) fail("Non-relocatable dependency: $dependency")
        } else if ("/" in dependency) {
            fail("Absolute/path ELF dependency: $dependency")
        }
    }

    private fun validateElfSearch(
        path: Path,
        info: BinaryInfo,
        shipped: Map<String, Path>,
    ) {
        val search =
            info.rpaths.flatMap { it.split(":") }.map { path.parent.resolve(it.removePrefix("\$ORIGIN").trimStart('/')) }
        for (dependency in info.dependencies.filterNot { external(it, LINUX_CUDA) }) {
            val bundled = resolveLoose(shipped[dependency] ?: fail("Unresolved native dependency: $dependency"))
            if (search.none { resolveLoose(it.resolve(dependency)) == bundled }) {
                fail("ELF rpath cannot reach bundled dependency: $dependency required by $path")
            }
        }
    }
}
