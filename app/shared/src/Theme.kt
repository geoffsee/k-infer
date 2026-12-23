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

private fun Color.contrastingText() = if (luminance() > 0.179f) Color.Black else Color.White

internal class ChatColors(
    p: Palette,
) {
    private val studio = p === palettes.first()
    val background = p.bgPrimary
    val surface = p.bgSecondary
    val panel = p.bgTertiary
    val border = p.border
    val accent = if (p.blue.luminance() < 0.19f) p.purple else p.blue
    val accentMuted = if (studio) Color(0xFF8F6840) else lerp(accent, p.fgSecondary, 0.4f)
    val live = p.cyan
    val liveMuted = if (studio) Color(0xFF3D7A72) else lerp(live, p.fgSecondary, 0.4f)
    val text = p.fgPrimary
    val secondaryText = p.fgSecondary
    val subtleText = if (studio) p.fgMuted else lerp(p.fgMuted, p.fgSecondary, 0.72f)
    val danger = p.red
    val cursor = p.cursor
    val userBubble = if (studio) Color(0xFF2A382C) else p.selection
    val assistantBubble = if (studio) Color(0xFF1A2430) else panel
    val atmosphere =
        Brush.verticalGradient(
            if (studio) {
                listOf(Color(0xFF121A22), background, Color(0xFF0C1218))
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
            errorContainer = lerp(background, danger, 0.2f),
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
            displayLarge =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 40.sp,
                    lineHeight = 46.sp,
                    letterSpacing = (-0.5).sp,
                ),
            headlineLarge =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 30.sp,
                    lineHeight = 36.sp,
                    letterSpacing = (-0.3).sp,
                ),
            headlineMedium =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 26.sp,
                    lineHeight = 32.sp,
                    letterSpacing = (-0.2).sp,
                ),
            headlineSmall =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 22.sp,
                    lineHeight = 28.sp,
                    letterSpacing = (-0.2).sp,
                ),
            titleLarge =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 18.sp,
                    lineHeight = 24.sp,
                ),
            titleMedium =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.Medium,
                    fontSize = 15.sp,
                    lineHeight = 22.sp,
                    letterSpacing = 0.1.sp,
                ),
            titleSmall =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.Medium,
                    fontSize = 13.sp,
                    lineHeight = 18.sp,
                    letterSpacing = 0.15.sp,
                ),
            bodyLarge =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.Normal,
                    fontSize = 16.sp,
                    lineHeight = 24.sp,
                ),
            bodyMedium =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.Normal,
                    fontSize = 14.sp,
                    lineHeight = 21.sp,
                ),
            bodySmall =
                TextStyle(
                    fontFamily = sans,
                    fontWeight = FontWeight.Normal,
                    fontSize = 12.sp,
                    lineHeight = 17.sp,
                ),
            labelLarge =
                TextStyle(
                    fontFamily = mono,
                    fontWeight = FontWeight.Medium,
                    fontSize = 12.sp,
                    lineHeight = 16.sp,
                    letterSpacing = 0.4.sp,
                ),
            labelMedium =
                TextStyle(
                    fontFamily = mono,
                    fontWeight = FontWeight.Normal,
                    fontSize = 11.sp,
                    lineHeight = 15.sp,
                    letterSpacing = 0.3.sp,
                ),
            labelSmall =
                TextStyle(
                    fontFamily = mono,
                    fontWeight = FontWeight.Normal,
                    fontSize = 10.sp,
                    lineHeight = 14.sp,
                    letterSpacing = 0.4.sp,
                ),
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
