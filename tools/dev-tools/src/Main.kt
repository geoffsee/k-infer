package org.gsio.kinfer.devtools

import org.gsio.kinfer.nativetools.CommandLine
import org.gsio.kinfer.nativetools.UsageException
import org.gsio.kinfer.nativetools.runNativeCli
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.readText
import kotlin.system.exitProcess

private const val USAGE_ERROR = 2
internal const val USAGE =
    "usage: dev-tools {native,coverage,check,lint,format,detekt,model-store-e2e,api-check} [options]\n" +
        "coverage/check: [-m MODULE]... [--build-dir DIR] [--min-line-coverage PERCENT]\n" +
        "api-check: {health,models,chat} FILE"

fun main(args: Array<String>) {
    exitProcess(runDevCli(args.toList(), projectRoot(Path.of("").toAbsolutePath())))
}

/** The nearest directory containing project.yaml, so the CLI works from any checkout subdirectory. */
internal fun projectRoot(start: Path): Path =
    generateSequence(start) { it.parent }.firstOrNull { Files.isRegularFile(it.resolve("project.yaml")) } ?: start

internal fun runDevCli(
    args: List<String>,
    root: Path,
    run: (List<String>, Path) -> Int = ::runCommand,
): Int =
    try {
        dispatch(args, root, run)
    } catch (error: UsageException) {
        System.err.println("$USAGE\nerror: ${error.message}")
        USAGE_ERROR
    } catch (error: IllegalArgumentException) {
        System.err.println("dev-tools: ${error.message}")
        1
    } catch (error: IllegalStateException) {
        System.err.println("dev-tools: ${error.message}")
        1
    } catch (error: IOException) {
        System.err.println("dev-tools: $error")
        1
    } catch (error: org.xml.sax.SAXException) {
        System.err.println("dev-tools: invalid report XML: ${error.message}")
        1
    } catch (error: NoSuchElementException) {
        System.err.println("dev-tools: missing JSON field: ${error.message}")
        1
    }

private fun usage(
    valid: Boolean,
    message: () -> String,
) {
    if (!valid) throw UsageException(message())
}

private fun dispatch(
    args: List<String>,
    root: Path,
    run: (List<String>, Path) -> Int,
): Int {
    usage(args.isNotEmpty()) { "Expected a command" }
    val command = args.first()
    val rest = args.drop(1)
    return when (command) {
        "native" -> {
            runNativeCli(rest, root)
        }

        "api-check" -> {
            usage(rest.size == 2) { "Expected check kind and JSON file" }
            checkApi(rest.first(), decodeObject(Path.of(rest.last()).readText()))
            0
        }

        "model-store-e2e" -> {
            usage(rest.isEmpty()) { "model-store-e2e accepts no options" }
            modelStoreE2e(root, run)
            0
        }

        "coverage", "check" -> {
            val options = qualityOptions(rest)
            val runner = CoverageRunner(root, run)
            if (command == "coverage") runner.coverage(options) else runner.check(options)
        }

        "lint", "format", "detekt" -> {
            usage(rest.isEmpty()) { "$command accepts no options" }
            val delegated = if (command == "format") listOf("do", "format") else listOf("check", command)
            run(listOf(root.resolve("kotlin").toString()) + delegated, root)
        }

        "--help", "-h" -> {
            println(USAGE)
            0
        }

        else -> {
            usage(false) { "Unknown command: $command" }
            USAGE_ERROR
        }
    }
}

internal fun qualityOptions(args: List<String>): QualityOptions {
    val line =
        CommandLine.parse(
            args,
            mapOf("-m" to "--module", "--module" to "--module", "--build-dir" to "--build-dir", "--min-line-coverage" to "--minimum"),
        )
    usage(line.positional.isEmpty()) { "Unexpected arguments: ${line.positional.joinToString()}" }
    val raw = line.value("--minimum")
    val minimum = raw?.toDoubleOrNull() ?: MIN_LINE_COVERAGE
    usage(raw == null || raw.toDoubleOrNull() != null) { "Invalid minimum: $raw" }
    usage(minimum.isFinite() && minimum in 0.0..MAX_PERCENT) { "Minimum must be between 0 and 100" }
    return QualityOptions(minimum, line.value("--build-dir")?.let { Path.of(it).toAbsolutePath() }, line.values("--module"))
}
