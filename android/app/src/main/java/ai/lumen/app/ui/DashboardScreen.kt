package ai.lumen.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import ai.lumen.app.LumenApplication
import ai.lumen.app.engine.EngineSelfTest
import ai.lumen.app.engine.HardwareProfile
import ai.lumen.app.engine.NativeEngine

@Composable
fun DashboardScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    var profile by remember { mutableStateOf<HardwareProfile?>(null) }
    var version by remember { mutableStateOf("engine: checking…") }
    var selfTest by remember { mutableStateOf<EngineSelfTest.Result?>(null) }
    var crash by remember { mutableStateOf<String?>(null) }

    LaunchedEffect(Unit) {
        profile = HardwareProfile.read(context)
        // Anything at the JNI boundary can fail on a specific device: report it
        // instead of crashing on the first screen.
        version = runCatching { NativeEngine.version() }
            .getOrElse { "engine unavailable: ${it.message}" }
        crash = LumenApplication.lastCrash(context)
        selfTest = EngineSelfTest.run()
    }

    Column(
        modifier = modifier.padding(16.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("PROJECT LUMEN AI", style = MaterialTheme.typography.headlineSmall)
        Text(
            version,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        selfTest?.let { t ->
            InfoCard(if (t.ok) "Engine self-test: passed (${t.millis} ms)" else "Engine self-test: FAILED") {
                Text(
                    t.message,
                    style = MaterialTheme.typography.bodySmall,
                    color = if (t.ok) MaterialTheme.colorScheme.onSurface
                    else MaterialTheme.colorScheme.error,
                )
            }
        }

        crash?.let { trace ->
            InfoCard("Previous crash (this is why the app died last time)") {
                Text(
                    trace.takeLast(1200),
                    style = MaterialTheme.typography.bodySmall,
                )
                androidx.compose.material3.TextButton(
                    onClick = {
                        LumenApplication.clearCrash(context)
                        crash = null
                    },
                ) { Text("Clear") }
            }
        }

        profile?.let { p ->
            InfoCard("Hardware profile") {
                Stat("RAM", "${p.availableRamMb} / ${p.totalRamMb} MiB free")
                Stat("Cores", "${p.cores}")
                Stat("Low-RAM device", if (p.lowRamDevice) "yes" else "no")
                Stat("Thermal", p.describeThermal())
                Stat("Battery", "${p.batteryPercent}%${if (p.charging) " (charging)" else ""}")
                Stat("Storage free", "${p.storageFreeMb} MiB")
            }

            val recommended = p.recommendConfig()
            InfoCard("Recommended model") {
                Text(recommended.toString(), style = MaterialTheme.typography.bodySmall)
                Stat("Parameters", "${recommended.approxParams()}")
                Stat("Training memory", "%.2f MiB".format(recommended.trainingMemoryMb()))
                Stat("Budget", "${p.safeBudgetMb} MiB")
                Stat("Batch size", "${p.recommendedBatch(recommended)}")
            }

            InfoCard("Why these numbers") {
                Text(
                    "Limits are derived from the device at runtime: training needs " +
                        "4 float32 buffers per parameter (weights, gradients, and the two " +
                        "Adam moments), so a model only loads if 16 x params bytes fit in " +
                        "35% of free RAM. Batch size shrinks when the device is warm or " +
                        "the battery is low.",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
}

@Composable
fun InfoCard(title: String, content: @Composable () -> Unit) {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            content()
        }
    }
}

@Composable
fun Stat(label: String, value: String) {
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, style = MaterialTheme.typography.bodyMedium,
             color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.bodyMedium)
    }
}
