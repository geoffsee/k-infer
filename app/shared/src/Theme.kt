// Theme colours and blend factors are data: naming every literal would only
// rename it. Sizes and durations elsewhere in the module stay named.
@file:Suppress("MagicNumber")

package org.gsio.kkt

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.gsio.kkt.resources.Res
import org.gsio.kkt.resources.ibm_plex_mono_medium
import org.gsio.kkt.resources.ibm_plex_mono_regular
import org.gsio.kkt.resources.ibm_plex_sans_medium
import org.gsio.kkt.resources.ibm_plex_sans_regular
import org.gsio.kkt.resources.ibm_plex_sans_semibold
import org.jetbrains.compose.resources.Font

internal class ThemeState(
    initialName: String? = readThemeName(),
    private val save: (String) -> Unit = ::saveThemeName,
) {
    private val selected = mutableStateOf(paletteByName(initialName))
    val palette get() = selected.value

    fun select(palette: Palette) {
        selected.value = palette
        save(palette.name)
    }
}

internal val LocalThemeState = staticCompositionLocalOf { ThemeState() }
private val LocalColors = staticCompositionLocalOf { ChatColors(palettes.first()) }
internal val chatColors: ChatColors @Composable get() = LocalColors.current

// Luminance above which black text reads better than white on a filled surface.
private const val LIGHT_SURFACE_LUMINANCE = 0.179f

// Accents dimmer than this lose contrast against the dark background, so the
// palette's purple stands in for them.
private const val ACCENT_LUMINANCE_FLOOR = 0.19f

// How far a colour is blended toward its base: accent and live variants, subtle
// text, and the error container respectively.
private const val ACCENT_MUTE_MIX = 0.4f
private const val SUBTLE_TEXT_MIX = 0.72f
private const val ERROR_CONTAINER_MIX = 0.2f

// Studio-only shades that no palette supplies.
private val STUDIO_ACCENT_MUTED = Color(0xFF8F6840)
private val STUDIO_LIVE_MUTED = Color(0xFF3D7A72)
private val STUDIO_USER_BUBBLE = Color(0xFF2A382C)
private val STUDIO_ASSISTANT_BUBBLE = Color(0xFF1A2430)
private val STUDIO_ATMOSPHERE_TOP = Color(0xFF121A22)
private val STUDIO_ATMOSPHERE_BOTTOM = Color(0xFF0C1218)

private fun Color.contrastingText() = if (luminance() > LIGHT_SURFACE_LUMINANCE) Color.Black else Color.White

internal class ChatColors(
    p: Palette,
) {
    private val studio = p === palettes.first()
    val background = p.bgPrimary
    val surface = p.bgSecondary
    val panel = p.bgTertiary
    val border = p.border
    val accent = if (p.blue.luminance() < ACCENT_LUMINANCE_FLOOR) p.purple else p.blue
    val accentMuted = if (studio) STUDIO_ACCENT_MUTED else lerp(accent, p.fgSecondary, ACCENT_MUTE_MIX)
    val live = p.cyan
    val liveMuted = if (studio) STUDIO_LIVE_MUTED else lerp(live, p.fgSecondary, ACCENT_MUTE_MIX)
    val text = p.fgPrimary
    val secondaryText = p.fgSecondary
    val subtleText = if (studio) p.fgMuted else lerp(p.fgMuted, p.fgSecondary, SUBTLE_TEXT_MIX)
    val danger = p.red
    val cursor = p.cursor
    val userBubble = if (studio) STUDIO_USER_BUBBLE else p.selection
    val assistantBubble = if (studio) STUDIO_ASSISTANT_BUBBLE else panel
    val atmosphere =
        Brush.verticalGradient(
            if (studio) {
                listOf(STUDIO_ATMOSPHERE_TOP, background, STUDIO_ATMOSPHERE_BOTTOM)
            } else {
                listOf(surface, background, background)
            },
        )
    val scheme =
        darkColorScheme(
            primary = accent,
            onPrimary = accent.contrastingText(),
            primaryContainer = p.selection,
            onPrimaryContainer = text,
            secondary = live,
            onSecondary = live.contrastingText(),
            secondaryContainer = assistantBubble,
            onSecondaryContainer = text,
            tertiary = p.magenta,
            background = background,
            onBackground = text,
            surface = surface,
            surfaceContainer = panel,
            surfaceContainerHigh = p.lineHighlight,
            onSurface = text,
            surfaceVariant = panel,
            onSurfaceVariant = secondaryText,
            outline = border,
            outlineVariant = p.lineHighlight,
            error = danger,
            onError = danger.contrastingText(),
            errorContainer = lerp(background, danger, ERROR_CONTAINER_MIX),
            onErrorContainer = text,
        )
}

private val KInferShapes =
    Shapes(
        extraSmall = RoundedCornerShape(6.dp),
        small = RoundedCornerShape(10.dp),
        medium = RoundedCornerShape(14.dp),
        large = RoundedCornerShape(20.dp),
        extraLarge = RoundedCornerShape(28.dp),
    )

// Typography rows differ only in family, weight and metrics, so each row is one
// call; letterSpacing stays optional because most styles leave it unset.
private fun textStyle(
    family: FontFamily,
    weight: FontWeight,
    size: Int,
    lineHeight: Int,
    letterSpacing: Double? = null,
): TextStyle =
    TextStyle(
        fontFamily = family,
        fontWeight = weight,
        fontSize = size.sp,
        lineHeight = lineHeight.sp,
        letterSpacing = letterSpacing?.sp ?: TextUnit.Unspecified,
    )

@Composable
private fun rememberKInferTypography(): Typography {
    val sans =
        FontFamily(
            Font(Res.font.ibm_plex_sans_regular, FontWeight.Normal),
            Font(Res.font.ibm_plex_sans_medium, FontWeight.Medium),
            Font(Res.font.ibm_plex_sans_semibold, FontWeight.SemiBold),
        )
    val mono =
        FontFamily(
            Font(Res.font.ibm_plex_mono_regular, FontWeight.Normal),
            Font(Res.font.ibm_plex_mono_medium, FontWeight.Medium),
        )
    return remember(sans, mono) {
        Typography(
            displayLarge = textStyle(sans, FontWeight.SemiBold, 40, 46, -0.5),
            headlineLarge = textStyle(sans, FontWeight.SemiBold, 30, 36, -0.3),
            headlineMedium = textStyle(sans, FontWeight.SemiBold, 26, 32, -0.2),
            headlineSmall = textStyle(sans, FontWeight.SemiBold, 22, 28, -0.2),
            titleLarge = textStyle(sans, FontWeight.SemiBold, 18, 24),
            titleMedium = textStyle(sans, FontWeight.Medium, 15, 22, 0.1),
            titleSmall = textStyle(sans, FontWeight.Medium, 13, 18, 0.15),
            bodyLarge = textStyle(sans, FontWeight.Normal, 16, 24),
            bodyMedium = textStyle(sans, FontWeight.Normal, 14, 21),
            bodySmall = textStyle(sans, FontWeight.Normal, 12, 17),
            labelLarge = textStyle(mono, FontWeight.Medium, 12, 16, 0.4),
            labelMedium = textStyle(mono, FontWeight.Normal, 11, 15, 0.3),
            labelSmall = textStyle(mono, FontWeight.Normal, 10, 14, 0.4),
        )
    }
}

@Composable
fun KInferTheme(content: @Composable () -> Unit) {
    val state = LocalThemeState.current
    val palette = state.palette
    val colors = remember(palette) { ChatColors(palette) }
    MaterialTheme(
        colorScheme = colors.scheme,
        typography = rememberKInferTypography(),
        shapes = KInferShapes,
    ) {
        CompositionLocalProvider(
            LocalColors provides colors,
            LocalTextSelectionColors provides TextSelectionColors(colors.accent, palette.selection.copy(alpha = 0.8f)),
            content = content,
        )
    }
}
