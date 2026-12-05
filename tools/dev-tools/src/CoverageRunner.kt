package org.gsio.kinfer.devtools

import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.writeText

internal data class QualityOptions(
    val minimum: Double = MIN_LINE_COVERAGE,
    val buildDir: Path? = null,
    val modules: List<String> = emptyList(),
) {
    val layout: List<String> get() = buildDir?.let { listOf("--build-dir", it.toString()) }.orEmpty()
}

internal class CoverageRunner(
    private val root: Path,
    private val run: (List<String>, Path) -> Int = ::runCommand,
    private val tool: (String) -> Path = { ensureTool(KOVER_TOOLS.getValue(it), root.resolve("build/quality-tools")) },
) {
    fun coverage(options: QualityOptions): Int {
        val modules = selectModules(options.modules)
        val build = options.buildDir?.toAbsolutePath() ?: root.resolve("build")
        val work = build.resolve("kover")
        val reports = build.resolve("reports/kover")
        val agent = tool("kover-agent")
        val cli = tool("kover-cli")
        for (stale in listOf(work, reports)) {
            if (Files.exists(stale)) check(stale.toFile().deleteRecursively()) { "Cannot remove stale coverage: $stale" }
        }
        Files.createDirectories(work)
        val binaries = instrument(modules, options, work, agent)
        val classes = classes(modules, options, build, work)
        Files.createDirectories(reports)
        val xml = reports.resolve("report.xml")
        val command =
            mutableListOf("java", "-jar", cli.toString(), "report").apply {
                addAll(binaries.map(Path::toString))
                addAll(listOf("--title", "k-infer JVM coverage", "--xml", xml.toString(), "--html", reports.resolve("html").toString()))
                classes.forEach { addAll(listOf("--classfiles", it.toString())) }
                modules.flatMap { sourceDirs(root.resolve(it), "src") }.forEach { addAll(listOf("--src", it.toString())) }
                addAll(listOf("--include", "org.gsio.*", "--exclude", "org.gsio.kkt.resources.*", "--exclude", "*\$\$serializer"))
            }
        check(run(command, root) == 0 && Files.isRegularFile(xml)) { "Kover report generation failed" }
        println("Least-covered files (missed/covered lines):")
        fileCoverage(xml)
            .sortedWith(compareByDescending<FileCoverage> { it.missed }.thenByDescending { it.covered })
            .take(LEAST_COVERED_COUNT)
            .forEach { println("  ${it.missed} / ${it.covered}  ${it.path}") }
        println("Coverage reports: ${reports.resolve("html/index.html")}, $xml")
        return enforceThreshold(xml, options.minimum)
    }

    private fun selectModules(only: List<String>): List<String> {
        val modules = projectModules(root).filter { isJvmModule(root.resolve(it)) }
        val unknown = only.toSet() - modules.map { Path.of(it).fileName.toString() }.toSet()
        check(unknown.isEmpty()) { "Unknown JVM modules: ${unknown.sorted().joinToString()}" }
        return modules.filter { only.isEmpty() || Path.of(it).fileName.toString() in only }
    }

    private fun instrument(
        modules: List<String>,
        options: QualityOptions,
        work: Path,
        agent: Path,
    ): List<Path> {
        val binaries = mutableListOf<Path>()
        val failures = mutableListOf<String>()
        for (module in modules.filter { hasTests(root.resolve(it)) }) {
            val name = Path.of(module).fileName.toString()
            val ic = work.resolve("$name.ic")
            val args = work.resolve("$name.args")
            args.writeText("report.file=$ic\nreport.append=false\ninclude=org.gsio.*\n")
            val command =
                listOf(root.resolve("kotlin").toString(), "test") + options.layout +
                    listOf("-m", name, "-p", "jvm", "--jvm-args=-javaagent:$agent=file:$args")
            if (run(command, root) != 0) failures += name
            if (Files.isRegularFile(ic)) binaries.add(ic)
        }
        check(failures.isEmpty()) { "JVM tests failed under coverage: ${failures.joinToString()}" }
        check(binaries.isNotEmpty()) { "No coverage data was recorded" }
        return binaries
    }

    private fun classes(
        modules: List<String>,
        options: QualityOptions,
        build: Path,
        work: Path,
    ): List<Path> =
        modules.mapNotNull { module ->
            val name = Path.of(module).fileName.toString()
            check(run(listOf(root.resolve("kotlin").toString(), "task") + options.layout + ":$name:jarJvm", root) == 0) {
                "Could not build $name classes"
            }
            val jars =
                Files.list(build.resolve("tasks/_${name}_jarJvm")).use { paths ->
                    paths.filter { it.toString().endsWith(".jar") }.sorted().toList()
                }
            check(jars.size == 1) { "Expected one jar for $name, found ${jars.size}" }
            val dest = work.resolve("classes/$name")
            if (extractClasses(jars.single(), dest) > 0) dest else null
        }

    fun check(options: QualityOptions): Int =
        runChecks(
            linkedMapOf(
                "toolchain" to {
                    run(
                        listOf(root.resolve("kotlin").toString(), "check") + options.layout + options.modules.flatMap { listOf("-m", it) },
                        root,
                    )
                },
                "coverage" to { coverage(options) },
            ),
        )

    private companion object {
        const val LEAST_COVERED_COUNT = 15
    }
}

internal fun runChecks(steps: Map<String, () -> Int>): Int {
    val failed =
        steps
            .filter { (name, step) ->
                try {
                    step() != 0
                } catch (error: IllegalStateException) {
                    System.err.println("$name: ${error.message}")
                    true
                } catch (error: java.io.IOException) {
                    System.err.println("$name: $error")
                    true
                }
            }.keys
    if (failed.isEmpty()) {
        println("All quality checks passed")
        return 0
    }
    System.err.println("Failed checks: ${failed.joinToString()}")
    return 1
}
