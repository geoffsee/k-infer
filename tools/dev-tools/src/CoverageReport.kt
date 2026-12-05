package org.gsio.kinfer.devtools

import org.w3c.dom.Element
import java.nio.file.Path
import javax.xml.XMLConstants
import javax.xml.parsers.DocumentBuilderFactory

internal const val MIN_LINE_COVERAGE = 70.0
internal const val MAX_PERCENT = 100.0

internal data class LineCoverage(
    val covered: Long,
    val missed: Long,
) {
    val percent: Double get() = MAX_PERCENT * covered / (covered + missed)
}

internal data class FileCoverage(
    val missed: Long,
    val covered: Long,
    val path: String,
)

private fun report(path: Path): Element {
    val factory = DocumentBuilderFactory.newInstance()
    // Kover emits a report DOCTYPE, but no external content is needed.
    factory.setFeature("http://xml.org/sax/features/external-general-entities", false)
    factory.setFeature("http://xml.org/sax/features/external-parameter-entities", false)
    factory.setFeature("http://apache.org/xml/features/nonvalidating/load-external-dtd", false)
    factory.setAttribute(XMLConstants.ACCESS_EXTERNAL_DTD, "")
    factory.setAttribute(XMLConstants.ACCESS_EXTERNAL_SCHEMA, "")
    return factory.newDocumentBuilder().parse(path.toFile()).documentElement
}

private fun Element.children(tag: String): List<Element> =
    (0 until childNodes.length).mapNotNull { childNodes.item(it) as? Element }.filter { it.tagName == tag }

private fun Element.lines(): LineCoverage {
    val counter = children("counter").firstOrNull { it.getAttribute("type") == "LINE" } ?: error("No LINE counter")
    val covered = counter.getAttribute("covered").toLong()
    val missed = counter.getAttribute("missed").toLong()
    check(covered >= 0 && missed >= 0) { "Invalid line counts" }
    return LineCoverage(covered, missed)
}

internal fun lineCoverage(path: Path): LineCoverage =
    report(path).lines().also { check(it.covered + it.missed > 0) { "Coverage report contains no lines" } }

internal fun fileCoverage(path: Path): List<FileCoverage> =
    report(path).children("package").flatMap { pkg ->
        pkg.children("sourcefile").map { source ->
            val lines = source.lines()
            FileCoverage(lines.missed, lines.covered, "${pkg.getAttribute("name")}/${source.getAttribute("name")}")
        }
    }

internal fun enforceThreshold(
    xml: Path,
    minimum: Double,
): Int {
    val lines = lineCoverage(xml)
    println(
        "JVM line coverage: %.2f%% (%d/%d lines), minimum %.2f%%"
            .format(lines.percent, lines.covered, lines.covered + lines.missed, minimum),
    )
    if (lines.percent >= minimum) return 0
    System.err.println("Coverage %.2f%% is below the %.2f%% minimum".format(lines.percent, minimum))
    return 1
}
