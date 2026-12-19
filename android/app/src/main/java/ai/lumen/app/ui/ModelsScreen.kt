package ai.lumen.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import ai.lumen.app.data.ExperimentStore
import ai.lumen.app.engine.BenchResult
import ai.lumen.app.engine.LumenConfig
import ai.lumen.app.engine.LumenSession
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Model manager: checkpoint files on disk, experiment history from SQLite, and
 * an on-device benchmark that measures the engine rather than quoting specs.
 */
@Composable
fun ModelsScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val store = remember { ExperimentStore(context) }
    val scope = rememberCoroutineScope()
    var bench by remember { mutableStateOf<BenchResult?>(null) }
    var busy by remember { mutableStateOf(false) }

    val experiments = remember { store.recentExperiments() }
    val files = remember {
        File(context.filesDir).listFiles()
            ?.filter { it.name.endsWith(".lumen") }
            ?.sortedByDescending { it.lastModified() }
            ?: emptyList()
    }
    val fmt = remember { SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US) }

    Column(modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Models & experiments", style = MaterialTheme.typography.titleLarge)

        Button(
            enabled = !busy,
            onClick = {
                busy = true
                scope.launch {
                    bench = withContext(Dispatchers.Default) {
                        val session = LumenSession(LumenConfig())
                        try {
                            session.bench(128, 3)
                        } finally {
                            session.close()
                        }
                    }
                    busy = false
                }
            },
        ) { Text(if (busy) "Benchmarking..." else "Benchmark this device") }

        bench?.let { b ->
            Text(
                "matmul 128^3: %.2f ms (%.2f GFLOP/s)\n".format(b.matmulMs, b.matmulGflops) +
                    "forward: %.2f ms (%.0f tok/s)\n".format(b.forwardMs, b.tokensPerSecond) +
                    "training memory: %.2f MiB | RSS %.1f MiB".format(b.trainingMemMb, b.rssMb),
                style = MaterialTheme.typography.bodySmall,
            )
        }

        Text("Checkpoints", style = MaterialTheme.typography.titleSmall)
        if (files.isEmpty()) {
            Text("None yet — train a model first.", style = MaterialTheme.typography.bodySmall)
        }
        LazyColumn(modifier = Modifier.weight(0.45f)) {
            items(files) { f ->
                Column(modifier = Modifier.padding(vertical = 4.dp)) {
                    Text(f.name, style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "%.2f MiB · %s".format(f.length() / 1048576.0, fmt.format(Date(f.lastModified()))),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Text("Experiment history", style = MaterialTheme.typography.titleSmall)
        LazyColumn(modifier = Modifier.weight(0.4f)) {
            items(experiments) { e ->
                Column(modifier = Modifier.padding(vertical = 4.dp)) {
                    Text(e.name, style = MaterialTheme.typography.bodyMedium)
                    val best = e.bestVal?.let { "best val %.4f".format(it) } ?: "no validation"
                    Text("${e.stepsDone} steps · $best",
                         style = MaterialTheme.typography.bodySmall,
                         color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}
