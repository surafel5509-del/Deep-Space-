package ai.lumen.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

// A deliberately small palette: one accent (violet), one signal colour (amber),
// and neutral surfaces. Every screen uses these roles instead of hard-coded
// colours, so light/dark mode cannot drift.
private val Violet = Color(0xFF6C5CE7)
private val VioletLight = Color(0xFFA29BFE)
private val Amber = Color(0xFFFFB020)
private val Ink = Color(0xFF0B1020)
private val Surface = Color(0xFF141A2E)
private val SurfaceHigh = Color(0xFF1D2440)

private val DarkColors = darkColorScheme(
    primary = VioletLight,
    onPrimary = Ink,
    primaryContainer = Violet,
    onPrimaryContainer = Color.White,
    secondary = Amber,
    onSecondary = Ink,
    background = Ink,
    onBackground = Color(0xFFE6E8F2),
    surface = Surface,
    onSurface = Color(0xFFE6E8F2),
    surfaceVariant = SurfaceHigh,
    onSurfaceVariant = Color(0xFFA8AFC7),
    error = Color(0xFFFF6B6B),
)

private val LightColors = lightColorScheme(
    primary = Violet,
    onPrimary = Color.White,
    primaryContainer = VioletLight,
    onPrimaryContainer = Ink,
    secondary = Color(0xFF8A5A00),
    background = Color(0xFFF7F7FB),
    onBackground = Ink,
    surface = Color.White,
    onSurface = Ink,
    surfaceVariant = Color(0xFFECEDF6),
    onSurfaceVariant = Color(0xFF4A5169),
    error = Color(0xFFB3261E),
)

private val LumenShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(22.dp),
    extraLarge = RoundedCornerShape(28.dp),
)

@Composable
fun LumenTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = if (isSystemInDarkTheme()) DarkColors else LightColors,
        typography = Typography(),
        shapes = LumenShapes,
        content = content,
    )
}
