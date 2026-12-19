package ai.lumen.app.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
    var selected by remember { mutableStateOf<File?>(null) }
    var note by remember { mutableStateOf("") }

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
                Column(
                    modifier = Modifier
                        .padding(vertical = 4.dp)
                        .clickable { selected = f },
                ) {
                    Text(f.name, style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "%.2f MiB · %s".format(f.length() / 1048576.0, fmt.format(Date(f.lastModified()))),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        // Post-training actions on the selected checkpoint. Quantisation and
        // packaging both run on the native model, off the main thread.
        selected?.let { file ->
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(
                    enabled = !busy,
                    onClick = {
                        busy = true
                        note = ""
                        scope.launch {
                            val report = withContext(Dispatchers.Default) {
                                val session = LumenSession(LumenConfig())
                                try {
                                    if (session.load(file)) session.quantize(8) else null
                                } finally {
                                    session.close()
                                }
                            }
                            note = report?.let {
                                "8-bit: %.5f mean relative weight error · %.2f → %.2f MiB".format(
                                    it.meanRelError, it.f32Mb, it.int8Mb,
                                )
                            } ?: "quantisation failed (is this a LUMEN checkpoint?)"
                            busy = false
                        }
                    },
                ) { Text("Quantise 8-bit") }

                OutlinedButton(
                    enabled = !busy,
                    onClick = {
                        busy = true
                        val out = File(context.filesDir, file.nameWithoutExtension + ".lumenpkg")
                        scope.launch {
                            val bytes = withContext(Dispatchers.Default) {
                                val session = LumenSession(LumenConfig())
                                try {
                                    if (session.load(file)) session.exportPackage(out) else -1L
                                } finally {
                                    session.close()
                                }
                            }
                            note = if (bytes > 0) {
                                "exported ${out.name} (%.2f MiB, single file)".format(bytes / 1048576.0)
                            } else {
                                "export failed"
                            }
                            busy = false
                        }
                    },
                ) { Text("Export package") }
            }
            if (note.isNotEmpty()) {
                Text(note, style = MaterialTheme.typography.bodySmall)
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
