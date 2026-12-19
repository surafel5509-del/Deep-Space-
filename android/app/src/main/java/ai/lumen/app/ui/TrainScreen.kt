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
import androidx.compose.material3.Button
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
import androidx.compose.ui.unit.dp
import ai.lumen.app.data.ExperimentStore
import ai.lumen.app.engine.HardwareProfile
import ai.lumen.app.engine.LumenSession
import ai.lumen.app.engine.TrainingController
import ai.lumen.app.engine.TrainingService
import ai.lumen.app.engine.TrainProgress
import ai.lumen.app.engine.TrainSettings
import java.io.File

/**
 * Training console.
 *
 * The corpus is imported through the system file picker (or pasted). Training
 * runs inside [TrainingService], a foreground service, so a long run survives
 * the user switching apps — which on a phone they always do. The UI only
 * observes state, so it can be recreated (rotation, process restart) without
 * affecting the run.
 */
@Composable
fun TrainScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val store = remember { ExperimentStore(context) }

    var corpus by remember { mutableStateOf("") }
    var corpusName by remember { mutableStateOf("paste") }
    var stepsText by remember { mutableStateOf("600") }
    var running by remember { mutableStateOf(TrainingController.running.value) }
    var progress by remember { mutableStateOf<TrainProgress?>(TrainingController.progress.value) }
    val history = remember { mutableStateListOf<Pair<Int, Double>>() }
    var expId by remember { mutableStateOf<Long?>(null) }

    val profile = remember { HardwareProfile.read(context) }
    val config = remember { profile.recommendConfig() }

    // Any UTF-8 text file the user picks: TinyShakespeare, source code, notes.
    val picker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { reader ->
                corpus = reader.readText()
                corpusName = uri.lastPathSegment?.substringAfterLast('/') ?: "imported"
            }
        }
    }

    // Follow the service. This effect survives recomposition and re-attaches to
    // a run that started in a previous composition or before a rotation.
    LaunchedEffect(Unit) {
        TrainingController.progress.collect { p ->
            if (p != null) {
                progress = p
                history.add(p.step to p.loss)
                expId?.let { store.logMetric(it, p.step, p.loss, p.gradNorm, p.tokensSeen, p.valLoss) }
            }
        }
    }
    LaunchedEffect(Unit) {
        TrainingController.running.collect { running = it }
    }
    LaunchedEffect(Unit) {
        TrainingController.result.collect { params ->
            val f = TrainingController.request.value?.outputFile
            if (params != null && params > 0 && f != null) {
                expId?.let { id -> store.recordModel(id, f.name, f.absolutePath, params, f.length()) }
            }
        }
    }

    Column(modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Training console", style = MaterialTheme.typography.titleLarge)
        Text(
            "model: d${config.dModel} / ${config.layers} layers / ${config.heads} heads " +
                "| ~${config.approxParams()} params | ${"%.2f".format(config.trainingMemoryMb())} MiB",
            style = MaterialTheme.typography.bodySmall,
        )

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { picker.launch(arrayOf("text/plain", "*/*")) }) {
                Text("Import text file")
            }
            Text(
                "$corpusName · ${corpus.length} chars",
                style = MaterialTheme.typography.bodySmall,
            )
        }

        OutlinedTextField(
            value = corpus,
            onValueChange = { corpus = it; corpusName = "paste" },
            label = { Text("Training text (UTF-8) — paste or import above") },
            modifier = Modifier.fillMaxWidth().weight(0.4f),
        )

        OutlinedTextField(
            value = stepsText,
            onValueChange = { stepsText = it },
            label = { Text("Optimiser steps") },
            modifier = Modifier.fillMaxWidth(),
        )

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                enabled = !running && corpus.length > 512,
                onClick = {
                    history.clear()
                    progress = null
                    val settings = TrainSettings(
                        totalSteps = stepsText.toIntOrNull() ?: 200,
                        batchSize = profile.recommendedBatch(config),
                        seqLen = minOf(64, config.block),
                    )
                    expId = store.createExperiment(
                        "mobile run ${System.currentTimeMillis()}",
                        config.toString(), config.approxParams(),
                    )
                    val out = File(context.filesDir, "model_${System.currentTimeMillis()}.lumen")
                    TrainingController.request.value = TrainingController.Request(
                        config = config,
                        settings = settings,
                        corpus = corpus,
                        valFrac = 0.05f,
                        seed = System.nanoTime(),
                        outputFile = out,
                    )
                    TrainingController.running.value = true
                    TrainingService.start(context)
                },
            ) { Text("Start training") }

            OutlinedButton(
                enabled = running,
                onClick = {
                    TrainingService.stop(context)
                    TrainingController.running.value = false
                },
            ) { Text("Stop") }
        }

        progress?.let { p ->
            val frac = p.step.toFloat() / p.totalSteps
            LinearProgressIndicator(progress = { frac }, modifier = Modifier.fillMaxWidth())
            Text(
                "step ${p.step}/${p.totalSteps}  loss %.4f  ppl %.2f  |g| %.3f  " +
                    "%.1fk tokens".format(p.loss, p.perplexity, p.gradNorm, p.tokensSeen / 1000.0),
                style = MaterialTheme.typography.bodySmall,
            )
            p.valLoss?.let { Text("validation loss %.4f (ppl %.2f)".format(it, kotlin.math.exp(it)),
                                  style = MaterialTheme.typography.bodySmall) }
        }

        Text("Loss history", style = MaterialTheme.typography.titleSmall)
        LazyColumn(modifier = Modifier.weight(0.3f)) {
            items(history.reversed()) { (step, loss) ->
                Text("step $step   loss %.4f".format(loss),
                     style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}
