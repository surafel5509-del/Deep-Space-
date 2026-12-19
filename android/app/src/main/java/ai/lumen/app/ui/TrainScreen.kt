package ai.lumen.app.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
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
import androidx.compose.ui.Modifier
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

/** A corpus larger than this is summarised instead of being put in a text field. */
private const val TEXT_FIELD_LIMIT = 20_000

/**
 * Training console.
 *
 * The corpus is the bundled Shakespeare corpus (1.1 MB) by default, so the app
 * trains out of the box; any UTF-8 file can be imported through the system file
 * picker instead. Training runs inside [TrainingService], so a long run survives
 * the user switching apps, and every failure is shown on screen rather than
 * killing the process.
 */
@Composable
fun TrainScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val store = remember { ExperimentStore(context) }

    var corpus by remember { mutableStateOf("") }
    var corpusName by remember { mutableStateOf("none") }
    var template by remember { mutableStateOf(ModelTemplate.MICRO) }
    var stepsText by remember { mutableStateOf(ModelTemplate.MICRO.recommendedSteps.toString()) }
    var running by remember { mutableStateOf(TrainingController.running.value) }
    var progress by remember { mutableStateOf<TrainProgress?>(TrainingController.progress.value) }
    var error by remember { mutableStateOf<String?>(TrainingController.error.value) }
    var savedModel by remember { mutableStateOf<File?>(null) }
    var sampleText by remember { mutableStateOf("") }
    var expId by remember { mutableStateOf<Long?>(null) }
    val history = remember { mutableStateListOf<Pair<Int, Double>>() }

    // Reading the device profile touches several platform services; a device
    // that refuses one of them must not take the screen down with it.
    val profile = remember {
        runCatching { HardwareProfile.read(context) }.getOrDefault(HardwareProfile.fallback())
    }

    // Load the bundled sample on first composition: the app must be usable
    // without importing anything.
    LaunchedEffect(Unit) {
        if (corpus.isEmpty()) {
            val text = withContext(Dispatchers.IO) {
                runCatching {
                    context.assets.open("sample_corpus.txt").bufferedReader().readText()
                }.getOrDefault("")
            }
            if (text.isNotEmpty() && corpus.isEmpty()) {
                corpus = text
                corpusName = "built-in sample (Shakespeare)"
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
        TrainingController.progress.collect { p ->
            if (p != null) {
                progress = p
                history.add(p.step to p.loss)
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
                expId?.let { store.recordModel(it, file.name, file.absolutePath, params, file.length()) }
                // Show what the finished model produces: a trained checkpoint
                // that nobody can sample from is not a finished run.
                sampleText = withContext(Dispatchers.IO) {
                    runCatching {
                        val cfg = TrainingController.request.value?.config ?: template.config
                        val s = LumenSession(cfg)
                        try {
                            s.load(file)
                            s.generate("\n", maxTokens = 220, temperature = 0.8f, topK = 40)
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
        modifier.fillMaxSize().padding(16.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text("Train a model", style = MaterialTheme.typography.titleLarge)
        Text(
            "device: ${profile.cores} cores · ${"%.1f".format(profile.totalRamMb / 1024.0)} GiB RAM" +
                " · suggested batch ${profile.recommendedBatch(template.config)}",
            style = MaterialTheme.typography.bodySmall,
        )

        Text("Model template", style = MaterialTheme.typography.titleSmall)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ModelTemplate.ALL.forEach { t ->
                FilterChip(
                    selected = template.id == t.id,
                    onClick = {
                        template = t
                        stepsText = t.recommendedSteps.toString()
                    },
                    label = { Text(t.name) },
                )
            }
        }
        Text(template.blurb, style = MaterialTheme.typography.bodySmall)
        Text(
            "${template.params} parameters · ${"%.2f".format(template.trainMemMb)} MiB training memory",
            style = MaterialTheme.typography.bodySmall,
        )

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { picker.launch(arrayOf("text/plain", "*/*")) }) {
                Text("Import text file")
            }
            OutlinedButton(
                enabled = !running,
                onClick = {
                    corpus = ""
                    corpusName = "loading built-in sample…"
                },
            ) { Text("Use built-in sample") }
            Text(
                "$corpusName · ${"%,d".format(corpus.length)} chars",
                style = MaterialTheme.typography.bodySmall,
            )
        }

        // A 1.1 MB corpus must never be pushed through a text field.
        if (corpus.length <= TEXT_FIELD_LIMIT) {
            OutlinedTextField(
                value = corpus,
                onValueChange = { corpus = it; corpusName = "pasted text" },
                label = { Text("Training text (UTF-8)") },
                modifier = Modifier.fillMaxWidth(),
            )
        } else {
            Card {
                Text(
                    "Using the built-in sample (1,115,394 characters of Shakespeare). " +
                        "Import a file or clear it to paste your own text.",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(12.dp),
                )
            }
        }

        OutlinedTextField(
            value = stepsText,
            onValueChange = { stepsText = it },
            label = { Text("Optimiser steps (100–10000)") },
            modifier = Modifier.fillMaxWidth(),
        )

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                enabled = !running && corpus.length > 512,
                onClick = {
                    error = null
                    savedModel = null
                    sampleText = ""
                    history.clear()
                    TrainingController.reset()
                    val steps = (stepsText.toIntOrNull() ?: template.recommendedSteps).coerceIn(50, 10_000)
                    val settings = TrainSettings(
                        totalSteps = steps,
                        batchSize = profile.recommendedBatch(template.config),
                        seqLen = minOf(64, template.config.block),
                    )
                    expId = store.createExperiment(
                        "${template.name} ${System.currentTimeMillis()}",
                        template.config.toString(),
                        template.params,
                    )
                    val out = File(context.filesDir, "model_${template.id}_${System.currentTimeMillis()}.lumen")
                    TrainingController.request.value = TrainingController.Request(
                        config = template.config,
                        settings = settings,
                        corpus = corpus,
                        valFrac = 0.05f,
                        seed = System.nanoTime(),
                        outputFile = out,
                    )
                    TrainingController.running.value = true
                    runCatching { TrainingService.start(context) }
                        .onFailure {
                            TrainingController.running.value = false
                            error = "could not start the training service: ${it.message}"
                        }
                },
            ) { Text(if (running) "Training…" else "Start full training") }

            OutlinedButton(
                enabled = running,
                onClick = {
                    TrainingService.stop(context)
                    TrainingController.running.value = false
                },
            ) { Text("Stop") }
        }

        error?.let {
            Card {
                Text(
                    "Error\n$it",
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(12.dp),
                )
            }
        }

        progress?.let { p ->
            LinearProgressIndicator(
                progress = { p.step.toFloat() / p.totalSteps },
                modifier = Modifier.fillMaxWidth(),
            )
            Text(
                "step ${p.step}/${p.totalSteps} · loss %.4f · ppl %.2f · |g| %.3f · %.1fk tokens"
                    .format(p.loss, p.perplexity, p.gradNorm, p.tokensSeen / 1000.0),
                style = MaterialTheme.typography.bodySmall,
            )
            p.valLoss?.let {
                Text(
                    "validation loss %.4f (ppl %.2f)".format(it, kotlin.math.exp(it)),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }

        savedModel?.let { f ->
            Text(
                "saved ${f.name} (%.2f MiB)".format(f.length() / 1048576.0),
                style = MaterialTheme.typography.titleSmall,
            )
        }
        if (sampleText.isNotEmpty()) {
            Text("What this model writes", style = MaterialTheme.typography.titleSmall)
            Text(
                sampleText,
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
            )
        }

        if (history.isNotEmpty()) {
            Text("Loss history", style = MaterialTheme.typography.titleSmall)
            LazyColumn(modifier = Modifier.fillMaxWidth()) {
                items(history.reversed()) { (step, loss) ->
                    Text(
                        "step $step   loss %.4f".format(loss),
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }
        }
    }
}
