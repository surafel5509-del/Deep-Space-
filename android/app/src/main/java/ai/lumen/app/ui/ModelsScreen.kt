package ai.lumen.app.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.TextButton
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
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
import ai.lumen.app.engine.GgufDownloader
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
 * Model manager: checkpoints, post-training actions, benchmarks, the optional
 * GGUF sample download, and experiment history.
 *
 * Layout note: one `verticalScroll` Column and **no** LazyColumn anywhere — a
 * lazy list nested in a scrollable parent throws during measure and was the
 * device crash this screen previously risked.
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
    var modelFiles by remember { mutableStateOf(listFiles(context)) }
    var ggufFiles by remember { mutableStateOf(GgufDownloader.localModels(context)) }
    var downloading by remember { mutableStateOf(false) }
    var cancelFlag by remember { mutableStateOf(false) }
    var progressBytes by remember { mutableStateOf(0L) }
    var progressTotal by remember { mutableStateOf<Long?>(null) }
    var downloadNote by remember { mutableStateOf("") }
    var urlText by remember { mutableStateOf(GgufDownloader.DEFAULT_URL) }
    val importLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            downloading = true
            cancelFlag = false
            progressBytes = 0
            progressTotal = null
            downloadNote = "importing…"
            scope.launch {
                val result = withContext(Dispatchers.IO) {
                    runCatching {
                        GgufDownloader.importFrom(context, uri) { seen, total ->
                            progressBytes = seen
                            progressTotal = total
                        }
                    }
                }
                downloadNote = result.fold(
                    onSuccess = { f ->
                        val header = runCatching { GgufDownloader.inspect(f) }.getOrNull()
                        "imported ${f.name} (%.1f MiB)%s".format(
                            f.length() / 1048576.0,
                            header?.let { " · ${it.summary()}" } ?: "",
                        )
                    },
                    onFailure = { "import failed: ${it.message}" },
                )
                ggufFiles = GgufDownloader.localModels(context)
                downloading = false
            }
        }
    }

    val experiments = remember { store.recentExperiments() }
    val fmt = remember { SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US) }

    Column(
        modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Models & experiments", style = MaterialTheme.typography.titleLarge)

        // ---------------------------------------------------------- benchmark
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Engine benchmark", style = MaterialTheme.typography.titleSmall)
                Text(
                    "Measured on this device, not quoted from a spec sheet.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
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
                ) { Text(if (busy) "Benchmarking…" else "Run benchmark") }
                bench?.let { b ->
                    Text(
                        "matmul 128³: %.2f ms (%.2f GFLOP/s)".format(b.matmulMs, b.matmulGflops),
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Text(
                        "forward: %.2f ms (%.0f tok/s) · train mem %.2f MiB · RSS %.1f MiB"
                            .format(b.forwardMs, b.tokensPerSecond, b.trainingMemMb, b.rssMb),
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }
        }

        // -------------------------------------------------------- checkpoints
        Text("Checkpoints (${modelFiles.size})", style = MaterialTheme.typography.titleMedium)
        if (modelFiles.isEmpty()) {
            Text("None yet — train a model on the Train tab.",
                 style = MaterialTheme.typography.bodySmall)
        }
        modelFiles.take(12).forEach { f ->
            val isSelected = selected?.absolutePath == f.absolutePath
            Card(
                Modifier.fillMaxWidth().clickable { selected = if (isSelected) null else f },
                colors = CardDefaults.cardColors(
                    containerColor = if (isSelected) MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surface,
                ),
            ) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(f.name, style = MaterialTheme.typography.titleSmall)
                    Text(
                        "%.2f MiB · %s".format(
                            f.length() / 1048576.0, fmt.format(Date(f.lastModified())),
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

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
                                "8-bit: %.5f mean relative weight error · %.2f → %.2f MiB"
                                    .format(it.meanRelError, it.f32Mb, it.int8Mb)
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
                                "exported ${out.name} (%.2f MiB, single file)"
                                    .format(bytes / 1048576.0)
                            } else "export failed"
                            busy = false
                        }
                    },
                ) { Text("Export package") }
            }
        }
        if (note.isNotEmpty()) {
            Text(note, style = MaterialTheme.typography.bodySmall)
        }

        // -------------------------------------------------------- GGUF models
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("GGUF models", style = MaterialTheme.typography.titleSmall)
                Text(
                    "SmolLM2-135M-Instruct, Q2_K (~90 MiB). Runs on-device in the Chat tab " +
                        "through LUMEN's own engine — no llama.cpp, no cloud.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                OutlinedTextField(
                    value = urlText,
                    onValueChange = { urlText = it },
                    label = { Text("Download URL (any Hugging Face GGUF link)") },
                    modifier = Modifier.fillMaxWidth(),
                    enabled = !downloading,
                )
                if (downloading || progressBytes > 0) {
                    val total = progressTotal
                    val fraction = if (total != null && total > 0) {
                        (progressBytes.toFloat() / total).coerceIn(0f, 1f)
                    } else 0f
                    LinearProgressIndicator(
                        progress = { fraction },
                        modifier = Modifier.fillMaxWidth().height(6.dp),
                    )
                    Text(
                        if (total != null) {
                            "%.1f of %.1f MiB".format(progressBytes / 1048576.0, total / 1048576.0)
                        } else {
                            "%.1f MiB".format(progressBytes / 1048576.0)
                        },
                        style = MaterialTheme.typography.labelSmall,
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        enabled = !downloading,
                        onClick = {
                            downloading = true
                            cancelFlag = false
                            progressBytes = 0
                            progressTotal = null
                            downloadNote = "resolving the file…"
                            scope.launch {
                                val attempts = mutableListOf<String>()
                                val trimmed = urlText.trim()
                                val sources = withContext(Dispatchers.IO) {
                                    if (trimmed.isEmpty() || trimmed == GgufDownloader.DEFAULT_URL) {
                                        GgufDownloader.candidateSources()
                                    } else {
                                        listOf(GgufDownloader.Source("your link", trimmed))
                                    }
                                }
                                var done: File? = null
                                for (source in sources) {
                                    if (cancelFlag) break
                                    downloadNote = "trying ${source.label}…"
                                    val result = withContext(Dispatchers.IO) {
                                        runCatching {
                                            GgufDownloader.download(
                                                context = context,
                                                url = source.url,
                                                onProgress = { seen, total ->
                                                    progressBytes = seen
                                                    progressTotal = total
                                                },
                                                isCancelled = { cancelFlag },
                                            )
                                        }
                                    }
                                    result.fold(
                                        onSuccess = { done = it },
                                        onFailure = {
                                            attempts += "${source.label}: ${it.message}"
                                        },
                                    )
                                    if (done != null) break
                                }
                                downloadNote = if (done != null) {
                                    val f = done!!
                                    val header = withContext(Dispatchers.IO) {
                                        runCatching { GgufDownloader.inspect(f) }.getOrNull()
                                    }
                                    buildString {
                                        append("ready: ${f.name} (%.1f MiB)".format(f.length() / 1048576.0))
                                        header?.let { append(" · ${it.summary()}") }
                                        append("\nOpen the Chat tab to use it.")
                                    }
                                } else if (cancelFlag) {
                                    "cancelled — the partial file is kept, press Download to resume"
                                } else {
                                    "download failed.\n" + attempts.joinToString("\n")
                                }
                                downloading = false
                                ggufFiles = GgufDownloader.localModels(context)
                            }
                        },
                    ) { Text(if (downloading) "Downloading…" else "Download sample") }

                    if (downloading) {
                        OutlinedButton(onClick = { cancelFlag = true }) { Text("Cancel") }
                    } else {
                        OutlinedButton(onClick = {
                            runCatching { importLauncher.launch(arrayOf("*/*")) }
                        }) { Text("Import file") }
                    }
                }
                if (downloadNote.isNotEmpty()) {
                    Text(downloadNote, style = MaterialTheme.typography.bodySmall)
                }

                if (ggufFiles.isNotEmpty()) {
                    Text("On this device", style = MaterialTheme.typography.labelLarge)
                }
                ggufFiles.forEach { f ->
                    val header = remember(f.name, f.length()) {
                        runCatching { GgufDownloader.inspect(f) }.getOrNull()
                    }
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.surfaceVariant,
                        ),
                    ) {
                        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text(f.name, style = MaterialTheme.typography.titleSmall)
                            Text(
                                "%.1f MiB · %s".format(
                                    f.length() / 1048576.0,
                                    header?.let { "${it.quantisation} · ${it.architecture ?: "?"}" }
                                        ?: "not readable as GGUF",
                                ),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                TextButton(
                                    onClick = {
                                        if (GgufDownloader.delete(f)) {
                                            ggufFiles = GgufDownloader.localModels(context)
                                            downloadNote = "deleted ${f.name}"
                                        } else {
                                            downloadNote = "could not delete ${f.name}"
                                        }
                                    },
                                ) { Text("Delete") }
                            }
                        }
                    }
                }
                Text(
                    "Only Llama-architecture GGUF files run today (SmolLM2, TinyLlama, " +
                        "Llama-2/3). A file that fails to load reports the engine's reason " +
                        "instead of crashing — see docs/GGUF.md.",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // ------------------------------------------------------ experiment log
        Text("Experiment history", style = MaterialTheme.typography.titleMedium)
        if (experiments.isEmpty()) {
            Text("No experiments recorded yet.", style = MaterialTheme.typography.bodySmall)
        }
        experiments.take(10).forEach { e ->
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(e.name, style = MaterialTheme.typography.titleSmall)
                    val best = e.bestVal?.let { "best val %.4f".format(it) } ?: "no validation"
                    Text(
                        "${e.stepsDone} steps · $best",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

private fun listFiles(context: android.content.Context): List<File> =
    context.filesDir.listFiles()
        ?.filter { it.name.endsWith(".lumen") || it.name.endsWith(".lumenpkg") }
        ?.sortedByDescending { it.lastModified() }
        ?: emptyList()
