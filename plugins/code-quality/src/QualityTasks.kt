package org.gsio.kinfer.quality

import org.jetbrains.amper.plugins.ExecutionAvoidance
import org.jetbrains.amper.plugins.Input
import org.jetbrains.amper.plugins.Output
import org.jetbrains.amper.plugins.TaskAction
import java.nio.file.Path

@TaskAction
fun lint(
    @Input(inferTaskDependency = false) moduleRoot: Path,
    @Input jar: Path,
    @Input editorConfig: Path,
    projectRoot: String,
    format: Boolean = false,
) {
    val files = kotlinFiles(moduleRoot)
    if (files.isEmpty()) return
    executeTool(
        jar,
        projectRoot,
        listOf("--relative", "--editorconfig=$editorConfig") +
            (if (format) listOf("--format") else emptyList()) +
            files.map { Path.of(projectRoot).relativize(it).toString() },
    )
}

@TaskAction(executionAvoidance = ExecutionAvoidance.Disabled)
fun detekt(
    @Input(inferTaskDependency = false) moduleRoot: Path,
    @Input jar: Path,
    @Input config: Path,
    @Output outputDir: Path,
    projectRoot: String,
) {
    val roots = sourceRoots(moduleRoot)
    if (roots.isEmpty()) return
    executeTool(
        jar,
        projectRoot,
        listOf(
            "--input",
            roots.joinToString(","),
            "--config",
            config.toString(),
            "--build-upon-default-config",
            "--base-path",
            projectRoot,
        ) +
            listOf("txt", "xml", "html").flatMap { type ->
                listOf("--report", "$type:${outputDir.resolve("detekt.$type")}")
            },
    )
}
