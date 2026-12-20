package ai.lumen.app.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import ai.lumen.app.data.ExperimentStore
import ai.lumen.app.engine.HardwareProfile
import ai.lumen.app.engine.LumenSession
import ai.lumen.app.engine.ModelTemplate
import ai.lumen.app.engine.TrainProgress
import ai.lumen.app.engine.TrainSettings
import ai.lumen.app.engine.TrainingController
import ai.lumen.app.engine.TrainingService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** Corpora larger than this are summarised instead of shown in a text field. */
private const val TEXT_FIELD_LIMIT = 20_000

/**
 * Training console.
 *
 * Layout note: this screen scrolls as a whole and contains **no** lazy list. A
 * LazyColumn inside a verticalScroll parent is measured with an infinite height
 * constraint and throws — that was the crash reported from the device, so the
 * rule is now explicit: one scroll container per screen, plain Column inside.
 */
@Composable
fun TrainScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val store = remember { ExperimentStore(context) }

    var corpus by remember { mutableStateOf("") }
    var corpusName by remember { mutableStateOf("loading…") }
    var template by remember { mutableStateOf(ModelTemplate.MICRO) }
    var stepsText by remember { mutableStateOf(ModelTemplate.MICRO.recommendedSteps.toString()) }
    var running by remember { mutableStateOf(TrainingController.running.value) }
    var progress by remember { mutableStateOf<TrainProgress?>(TrainingController.progress.value) }
    var error by remember { mutableStateOf<String?>(TrainingController.error.value) }
    var savedModel by remember { mutableStateOf<File?>(null) }
    var sampleText by remember { mutableStateOf("") }
    var expId by remember { mutableStateOf<Long?>(null) }
    var tokPerSec by remember { mutableStateOf(0.0) }
    var etaSeconds by remember { mutableStateOf(-1L) }
    val history = remember { mutableStateListOf<Double>() }

    val profile = remember {
        runCatching { HardwareProfile.read(context) }.getOrDefault(HardwareProfile.fallback())
    }

    LaunchedEffect(Unit) {
        if (corpus.isEmpty()) {
            val text = withContext(Dispatchers.IO) {
                runCatching {
                    context.assets.open("sample_corpus.txt").bufferedReader().readText()
                }.getOrDefault("")
            }
            if (text.isNotEmpty() && corpus.isEmpty()) {
                corpus = text
                corpusName = "built-in Shakespeare"
            } else if (text.isEmpty()) {
                corpusName = "none — import a text file"
            }
        }
    }

    val picker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            runCatching {
                context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { reader ->
                    corpus = reader.readText()
                    corpusName = uri.lastPathSegment?.substringAfterLast('/') ?: "imported"
                }
            }.onFailure { error = "could not read that file: ${it.message}" }
        }
    }

    LaunchedEffect(Unit) {
        var lastTokens = 0L
        var lastTime = System.currentTimeMillis()
        TrainingController.progress.collect { p ->
            if (p != null) {
                progress = p
                history.add(p.loss)
                if (history.size > 240) history.removeAt(0)
                val now = System.currentTimeMillis()
                val dt = (now - lastTime) / 1000.0
                if (dt > 0.5 && p.tokensSeen > lastTokens) {
                    tokPerSec = (p.tokensSeen - lastTokens) / dt
                    val remaining = (p.totalSteps - p.step).coerceAtLeast(0)
                    etaSeconds = if (tokPerSec > 1.0) {
                        (remaining * 16.0 * 64.0 / tokPerSec).toLong()
                    } else -1L
                    lastTokens = p.tokensSeen
                    lastTime = now
                }
                expId?.let { store.logMetric(it, p.step, p.loss, p.gradNorm, p.tokensSeen, p.valLoss) }
            }
        }
    }
    LaunchedEffect(Unit) { TrainingController.running.collect { running = it } }
    LaunchedEffect(Unit) { TrainingController.error.collect { error = it } }
    LaunchedEffect(Unit) {
        TrainingController.result.collect { params ->
            val file = TrainingController.request.value?.outputFile
            if (params != null && params > 0 && file != null) {
                savedModel = file
                tokPerSec = 0.0
                etaSeconds = -1L
                expId?.let { store.recordModel(it, file.name, file.absolutePath, params, file.length()) }
                sampleText = withContext(Dispatchers.IO) {
                    runCatching {
                        val cfg = TrainingController.request.value?.config ?: template.config
                        val s = LumenSession(cfg)
                        try {
                            s.load(file)
                            s.generate("\n", maxTokens = 240, temperature = 0.85f, topK = 40)
                        } finally {
                            s.close()
                        }
                    }.getOrElse { "could not sample the saved model: ${it.message}" }
                }
            } else if (params != null && params < 0) {
                error = "training finished but the checkpoint could not be saved"
            }
        }
    }

    Column(
        modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Train a language model", style = MaterialTheme.typography.titleLarge)
        Text(
            "${profile.cores} cores · ${"%,d".format(profile.availableRamMb)} MiB free · " +
                "batch ${profile.recommendedBatch(template.config)} · " +
                "RAM budget ${profile.safeBudgetMb} MiB",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        // ---------------------------------------------------------- templates
        Text("Model template", style = MaterialTheme.typography.titleMedium)
        ModelTemplate.ALL.forEach { t ->
            val selected = t.id == template.id
            Card(
                modifier = Modifier.fillMaxWidth().clickable(enabled = !running) {
                    template = t
                    stepsText = t.recommendedSteps.toString()
                },
                colors = CardDefaults.cardColors(
                    containerColor = if (selected) MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surfaceVariant,
                ),
            ) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(t.name, style = MaterialTheme.typography.titleSmall)
                        Text(
                            "${"%,d".format(t.params)} params · ${"%.0f".format(t.trainMemMb)} MiB · " +
                                "≈${t.estimateText}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Text(t.blurb, style = MaterialTheme.typography.bodySmall)
                }
            }
        }

        // ------------------------------------------------------------- corpus
        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Training text", style = MaterialTheme.typography.titleSmall)
                Text(
                    "$corpusName · ${"%,d".format(corpus.length)} characters",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(enabled = !running, onClick = {
                        picker.launch(arrayOf("text/plain", "*/*"))
                    }) { Text("Import file") }
                    OutlinedButton(enabled = !running, onClick = {
                        corpus = ""
                        corpusName = "pasting…"
                    }) { Text("Paste instead") }
                }
                if (corpus.length <= TEXT_FIELD_LIMIT) {
                    OutlinedTextField(
                        value = corpus,
                        onValueChange = { corpus = it; corpusName = "pasted text" },
                        label = { Text("Text (UTF-8)") },
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }
        }

        // -------------------------------------------------------------- steps
        OutlinedTextField(
            value = stepsText,
            onValueChange = { stepsText = it },
            label = { Text("Optimiser steps") },
            modifier = Modifier.fillMaxWidth(),
        )
        Text(
            "learning rate %.1e · batch %d · sequence %d".format(
                3e-3f * 64f / template.config.dModel,
                profile.recommendedBatch(template.config),
                minOf(64, template.config.block),
            ),
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(300, 1000, 4000).forEach { n ->
                FilterChip(
                    selected = stepsText == n.toString(),
                    onClick = { stepsText = n.toString() },
                    label = { Text("$n") },
                )
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                enabled = !running && corpus.length > 512,
                onClick = {
                    error = null
                    savedModel = null
                    sampleText = ""
                    history.clear()
                    tokPerSec = 0.0
                    etaSeconds = -1L
                    TrainingController.reset()
                    val steps = (stepsText.toIntOrNull() ?: template.recommendedSteps)
                        .coerceIn(50, 10_000)
                    // Width-aware learning rate: the 3e-3 that suits d=64 is too
                    // hot for d=256, so scale it down with model width.
                    val lr = (3e-3f * 64f / template.config.dModel).coerceIn(3e-4f, 3e-3f)
                    val settings = TrainSettings(
                        totalSteps = steps,
                        batchSize = profile.recommendedBatch(template.config),
                        seqLen = minOf(64, template.config.block),
                        learningRate = lr,
                    )
                    expId = store.createExperiment(
                        "${template.name} ${System.currentTimeMillis()}",
                        template.config.toString(),
                        template.params,
                    )
                    val out = File(
                        context.filesDir,
                        "model_${template.id}_${System.currentTimeMillis()}.lumen",
                    )
                    TrainingController.request.value = TrainingController.Request(
                        config = template.config,
                        settings = settings,
                        corpus = corpus,
                        valFrac = 0.05f,
                        seed = System.nanoTime(),
                        outputFile = out,
                    )
                    TrainingController.running.value = true
                    runCatching { TrainingService.start(context) }.onFailure {
                        TrainingController.running.value = false
                        error = "could not start training: ${it.message}"
                    }
                },
            ) { Text(if (running) "Training…" else "Start training") }

            OutlinedButton(
                enabled = running,
                onClick = {
                    TrainingService.stop(context)
                    TrainingController.running.value = false
                },
            ) { Text("Stop") }
        }

        error?.let {
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.errorContainer,
                ),
            ) {
                Text(
                    it,
                    color = MaterialTheme.colorScheme.onErrorContainer,
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(14.dp),
                )
            }
        }

        // ----------------------------------------------------------- progress
        progress?.let { p ->
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    LinearProgressIndicator(
                        progress = { p.step.toFloat() / p.totalSteps.coerceAtLeast(1) },
                        modifier = Modifier.fillMaxWidth().height(6.dp),
                    )
                    Text(
                        "step ${p.step}/${p.totalSteps} · loss %.4f · ppl %.2f"
                            .format(p.loss, p.perplexity),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        buildString {
                            if (tokPerSec > 0) append("%.0f tok/s · ".format(tokPerSec))
                            if (etaSeconds >= 0) append("ETA ${formatDuration(etaSeconds)} · ")
                            append("%.2fM tokens seen".format(p.tokensSeen / 1_000_000.0))
                            p.valLoss?.let { append(" · val %.4f".format(it)) }
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (history.size > 2) {
                        LossSparkline(history.toList(), Modifier.fillMaxWidth().height(64.dp))
                    }
                }
            }
        }

        // ------------------------------------------------------------- result
        savedModel?.let { f ->
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        "Saved ${f.name} (%.2f MiB)".format(f.length() / 1048576.0),
                        style = MaterialTheme.typography.titleSmall,
                    )
                    if (sampleText.isNotEmpty()) {
                        Text("What this model writes", style = MaterialTheme.typography.labelMedium)
                        Text(
                            sampleText.take(1200),
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun LossSparkline(losses: List<Double>, modifier: Modifier = Modifier) {
    val accent = MaterialTheme.colorScheme.primary
    val grid = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.25f)
    Box(modifier.background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(8.dp))) {
        Canvas(Modifier.fillMaxSize().padding(6.dp)) {
            if (losses.size < 2) return@Canvas
            val lo = losses.min()
            val hi = losses.max()
            val span = (hi - lo).takeIf { it > 1e-6 } ?: 1.0
            val dx = size.width / (losses.size - 1).toFloat()
            val path = Path()
            losses.forEachIndexed { i, v ->
                val x = i * dx
                val y = size.height * (1f - ((v - lo) / span)).toFloat()
                if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            drawLine(grid, Offset(0f, size.height), Offset(size.width, size.height), 1f)
            drawPath(
                path,
                brush = Brush.horizontalGradient(listOf(accent.copy(alpha = 0.5f), accent)),
                style = Stroke(width = 2.5f),
            )
        }
    }
}

private fun formatDuration(seconds: Long): String = when {
    seconds < 60 -> "${seconds}s"
    seconds < 3600 -> "${seconds / 60}m ${seconds % 60}s"
    else -> "${seconds / 3600}h ${(seconds % 3600) / 60}m"
}
