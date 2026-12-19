package ai.lumen.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val LumenBlue = Color(0xFF3E7BFA)
private val LumenDeep = Color(0xFF0B1220)
private val LumenAmber = Color(0xFFFFB020)

private val DarkColors = darkColorScheme(
    primary = LumenBlue,
    secondary = LumenAmber,
    background = LumenDeep,
    surface = Color(0xFF131C2B),
)

private val LightColors = lightColorScheme(
    primary = LumenBlue,
    secondary = Color(0xFF9A6700),
)

@Composable
fun LumenTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = if (isSystemInDarkTheme()) DarkColors else LightColors,
        typography = Typography(),
        content = content,
    )
}
