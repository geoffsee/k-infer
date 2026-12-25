@file:Suppress("MagicNumber") // Colors and coordinates of the icon.

package org.gsio.kkt

import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.painter.Painter

private val badge = Color(0xFF1B1F2A)
private val green = Color(0xFF2FD36B)
private val blue = Color(0xFF5AA9FF)
private val amber = Color(0xFFFFB020)
private val red = Color(0xFFFF4D4F)

internal fun indicatorColor(indicator: Indicator): Color =
    when (indicator) {
        Indicator.HEALTHY -> green
        Indicator.LOCAL -> blue
        Indicator.BUSY -> amber
        Indicator.ERROR -> red
    }

/** A geometric "k" on a dark badge, legible on light and dark menu bars, with an optional status dot. */
internal data class KInferIcon(
    val indicator: Indicator? = null,
) : Painter() {
    override val intrinsicSize = Size(256f, 256f)

    override fun DrawScope.onDraw() {
        val unit = size.minDimension

        fun at(
            x: Float,
            y: Float,
        ) = Offset(unit * x, unit * y)

        drawRoundRect(badge, at(0.04f, 0.04f), Size(unit * 0.92f, unit * 0.92f), CornerRadius(unit * 0.22f))
        val stroke = unit * 0.13f
        drawLine(Color.White, at(0.31f, 0.21f), at(0.31f, 0.79f), stroke, StrokeCap.Round)
        drawLine(Color.White, at(0.34f, 0.56f), at(0.68f, 0.28f), stroke, StrokeCap.Round)
        drawLine(Color.White, at(0.47f, 0.48f), at(0.68f, 0.77f), stroke, StrokeCap.Round)
        indicator?.let {
            drawCircle(badge, unit * 0.24f, at(0.76f, 0.76f))
            drawCircle(indicatorColor(it), unit * 0.18f, at(0.76f, 0.76f))
        }
    }
}
