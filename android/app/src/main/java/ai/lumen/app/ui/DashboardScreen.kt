package ai.lumen.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import ai.lumen.app.LumenApplication
import ai.lumen.app.engine.EngineSelfTest
import ai.lumen.app.engine.HardwareProfile
import ai.lumen.app.engine.ModelTemplate

@Composable
fun DashboardScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    var profile by remember { mutableStateOf<HardwareProfile?>(null) }
    var selfTest by remember { mutableStateOf<EngineSelfTest.Result?>(null) }
    var crash by remember { mutableStateOf<String?>(null) }
    var showCrash by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        profile = runCatching { HardwareProfile.read(context) }
            .getOrDefault(HardwareProfile.fallback())
        crash = LumenApplication.lastCrash(context)
        selfTest = EngineSelfTest.run()
    }

    Column(
        modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // --------------------------------------------------------------- hero
        Card(
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.primaryContainer,
            ),
        ) {
            Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("PROJECT LUMEN AI", style = MaterialTheme.typography.labelLarge)
                Text(
                    "Train and run language models entirely on this phone.",
                    style = MaterialTheme.typography.titleMedium,
                )
                val t = selfTest
                Text(
                    when {
                        t == null -> "running engine self-test…"
                        t.ok -> "engine OK · self-test passed in ${t.millis} ms"
                        else -> "engine FAILED: ${t.message}"
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = if (t?.ok == false) MaterialTheme.colorScheme.error
                    else MaterialTheme.colorScheme.onPrimaryContainer,
                )
            }
        }

        crash?.let { trace ->
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.errorContainer,
                ),
            ) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        "Previous crash",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                    )
                    Text(
                        if (showCrash) trace else trace.lineSequence().take(3).joinToString("\n"),
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        TextButton(onClick = { showCrash = !showCrash }) {
                            Text(if (showCrash) "Hide" else "Show full trace")
                        }
                        TextButton(onClick = {
                            LumenApplication.clearCrash(context)
                            crash = null
                        }) { Text("Dismiss") }
                    }
                }
            }
        }

        selfTest?.takeIf { !it.ok }?.let {
            InfoCard("What the engine said") {
                Text(it.message, style = MaterialTheme.typography.bodySmall)
            }
        }

        profile?.let { p ->
            Text("This device", style = MaterialTheme.typography.titleMedium)
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                StatCard("RAM free", "${"%,d".format(p.availableRamMb)} MiB", Modifier.weight(1f))
                StatCard("Cores", "${p.cores}", Modifier.weight(1f))
            }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                StatCard("Battery", "${p.batteryPercent}%", Modifier.weight(1f))
                StatCard("Thermal", p.describeThermal().substringBefore(" —"), Modifier.weight(1f))
            }

            val best = ModelTemplate.ALL.lastOrNull { it.trainMemMb <= p.safeBudgetMb }
                ?: ModelTemplate.NANO
            InfoCard("What this device can train") {
                Text(
                    "${best.name} · ${"%,d".format(best.params)} parameters · " +
                        "${"%.0f".format(best.trainMemMb)} MiB of training state " +
                        "(budget ${p.safeBudgetMb} MiB).",
                    style = MaterialTheme.typography.bodySmall,
                )
                Text(
                    "Larger templates are still selectable, but the OS may kill the app " +
                        "if free memory runs out mid-run. The budget is 35% of free RAM, " +
                        "and batch size shrinks when the device is hot or the battery is low.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            InfoCard("Memory arithmetic") {
                Text(
                    "Training keeps four float32 buffers per parameter: weights, " +
                        "gradients and two Adam moments — 16 bytes each. A 6.5M-parameter " +
                        "model therefore needs ~103 MiB before activations; int8 " +
                        "quantisation cuts the stored model 4x but not the training state.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        InfoCard("How this app is built") {
            Text(
                "Kotlin/Compose UI over a C++17 engine compiled with the NDK — the same " +
                    "engine the desktop CLI and the test suite use. 88 automated tests " +
                    "check the maths, gradients and serialisation; the training loop is " +
                    "multithreaded with bit-identical results.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun StatCard(label: String, value: String, modifier: Modifier = Modifier) {
    Card(modifier) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(label, style = MaterialTheme.typography.labelSmall,
                 color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(value, style = MaterialTheme.typography.titleMedium)
        }
    }
}

@Composable
fun InfoCard(title: String, content: @Composable () -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            content()
        }
    }
}
