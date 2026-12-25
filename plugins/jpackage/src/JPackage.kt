package org.gsio.kinfer.jpackage

import org.jetbrains.amper.plugins.Classpath
import org.jetbrains.amper.plugins.CompilationArtifact
import org.jetbrains.amper.plugins.ExecutionAvoidance
import org.jetbrains.amper.plugins.Input
import org.jetbrains.amper.plugins.Output
import org.jetbrains.amper.plugins.TaskAction
import java.nio.file.Path
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.io.path.ExperimentalPathApi
import kotlin.io.path.copyTo
import kotlin.io.path.createDirectories
import kotlin.io.path.deleteRecursively
import kotlin.io.path.div
import kotlin.io.path.exists
import kotlin.io.path.invariantSeparatorsPathString
import kotlin.io.path.isDirectory
import kotlin.io.path.isRegularFile
import kotlin.io.path.listDirectoryEntries
import kotlin.io.path.name
import kotlin.io.path.outputStream
import kotlin.io.path.relativeTo
import kotlin.io.path.walk

private const val HEX = 16

// Icon and app content are read straight from the module, so the task always runs.
@OptIn(ExperimentalPathApi::class)
@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
@Suppress("LongParameterList") // Each task input is a parameter.
fun jpackage(
    @Input appJar: CompilationArtifact,
    @Input runtimeClasspath: Classpath,
    mainClass: String?,
    @Input(inferTaskDependency = false) moduleRoot: Path,
    settings: JPackageSettings,
    @Output outputDir: Path,
) {
    checkNotNull(mainClass) { "Set settings.jvm.mainClass in the module to package" }
    val inputDir = outputDir / "input"
    val destDir = outputDir / "dist"
    // jpackage refuses to overwrite an existing app image or installer.
    outputDir.deleteRecursively()
    inputDir.createDirectories()

    val mainJar = appJar.artifact.copyTo(inputDir / appJar.artifact.name)
    val usedNames = mutableSetOf(mainJar.name)
    runtimeClasspath.resolvedFiles.filter { it != appJar.artifact }.forEach { entry ->
        // Different artifacts can share a file name (e.g. org.jetbrains.compose.runtime:runtime-desktop is an
        // empty redirect to androidx.compose.runtime:runtime-desktop), so make every name unique.
        val name = uniqueJarName(entry, usedNames)
        if (entry.isDirectory()) entry.jarTo(inputDir / name) else entry.copyTo(inputDir / name)
    }

    val command = jpackageCommand(findJpackage(), settings, moduleRoot, mainClass, mainJar, destDir)
    println("Running ${command.joinToString(" ")}")
    val exitCode = ProcessBuilder(command).inheritIO().start().waitFor()
    check(exitCode == 0) { "jpackage failed with exit code $exitCode" }

    destDir.listDirectoryEntries().forEach { println("Packaged $it") }
}

@Suppress("LongParameterList")
private fun jpackageCommand(
    executable: String,
    settings: JPackageSettings,
    moduleRoot: Path,
    mainClass: String,
    mainJar: Path,
    destDir: Path,
): List<String> =
    buildList {
        fun option(
            name: String,
            value: String?,
        ) {
            if (value != null) addAll(listOf(name, value))
        }
        add(executable)
        option("--type", settings.type.jpackageName)
        option("--name", settings.appName)
        option("--app-version", settings.appVersion)
        option("--input", mainJar.parent.toString())
        option("--main-jar", mainJar.name)
        option("--main-class", mainClass)
        option("--dest", destDir.toString())
        option("--vendor", settings.vendor)
        option("--mac-package-identifier", settings.macPackageIdentifier)
        option("--icon", settings.icon?.let { moduleRoot.resolve(it).normalize().toString() })
        option("--jlink-options", settings.jlinkOptions)
        settings.javaOptions.forEach { option("--java-options", it) }
        settings.appContent.map { moduleRoot.resolve(it).normalize() }.forEach { content ->
            if (content.exists()) {
                option("--app-content", content.toString())
            } else {
                println("Skipping missing app content $content")
            }
        }
    }

private fun uniqueJarName(
    entry: Path,
    usedNames: MutableSet<String>,
): String {
    val base = if (entry.isDirectory()) "${entry.parent.name}-${entry.name}.jar" else entry.name
    if (usedNames.add(base)) return base
    val hash =
        entry.invariantSeparatorsPathString
            .hashCode()
            .toUInt()
            .toString(HEX)
    return "${base.removeSuffix(".jar")}-$hash.jar".also { usedNames.add(it) }
}

@OptIn(ExperimentalPathApi::class)
private fun Path.jarTo(jar: Path) {
    JarOutputStream(jar.outputStream().buffered()).use { out ->
        walk().filter { it.isRegularFile() }.forEach { file ->
            out.putNextEntry(ZipEntry(file.relativeTo(this).invariantSeparatorsPathString))
            file.toFile().inputStream().use { it.copyTo(out) }
            out.closeEntry()
        }
    }
}

/** The Kotlin Toolchain runs on a JRE without jpackage, so look in JAVA_HOME, then on the PATH. */
private fun findJpackage(): String {
    val windows = System.getProperty("os.name").startsWith("Windows")
    val executable = if (windows) "jpackage.exe" else "jpackage"
    return listOfNotNull(System.getenv("JAVA_HOME"), System.getProperty("java.home"))
        .map { Path.of(it, "bin", executable) }
        .firstOrNull { it.exists() }
        ?.toString()
        ?: executable
}
