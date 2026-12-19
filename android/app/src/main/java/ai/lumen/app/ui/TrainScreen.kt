package ai.lumen.app.ui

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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import ai.lumen.app.data.ExperimentStore
import ai.lumen.app.engine.HardwareProfile
import ai.lumen.app.engine.LumenSession
import ai.lumen.app.engine.TrainProgress
import ai.lumen.app.engine.TrainSettings
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.io.File

/**
 * Training console. The corpus is any UTF-8 text file pushed to the app's
 * files directory (or pasted into the text field). Training runs in chunks so
 * the loss curve updates live and "Stop" is instant.
 */
@Composable
fun TrainScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val store = remember { ExperimentStore(context) }

    var corpus by remember { mutableStateOf("") }
    var stepsText by remember { mutableStateOf("600") }
    var running by remember { mutableStateOf(false) }
    var progress by remember { mutableStateOf<TrainProgress?>(null) }
    var job by remember { mutableStateOf<Job?>(null) }
    var sessionRef by remember { mutableStateOf<LumenSession?>(null) }
    val history = remember { mutableStateListOf<Pair<Int, Double>>() }

    val profile = remember { HardwareProfile.read(context) }
    val config = remember { profile.recommendConfig() }

    Column(modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("Training console", style = MaterialTheme.typography.titleLarge)
        Text(
            "model: d${config.dModel} / ${config.layers} layers / ${config.heads} heads " +
                "| ~${config.approxParams()} params | ${"%.2f".format(config.trainingMemoryMb())} MiB",
            style = MaterialTheme.typography.bodySmall,
        )

        OutlinedTextField(
            value = corpus,
            onValueChange = { corpus = it },
            label = { Text("Training text (UTF-8)") },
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
                    running = true
                    history.clear()
                    val settings = TrainSettings(
                        totalSteps = stepsText.toIntOrNull() ?: 200,
                        batchSize = profile.recommendedBatch(config),
                        seqLen = minOf(64, config.block),
                    )
                    job = scope.launch {
                        val session = LumenSession(config)
                        sessionRef = session
                        try {
                            session.loadCorpus(corpus, config.vocabSize)
                            val expId = store.createExperiment(
                                "mobile run ${System.currentTimeMillis()}",
                                config.toString(), config.approxParams(),
                            )
                            session.train(settings) { p ->
                                progress = p
                                history.add(p.step to p.loss)
                                store.logMetric(expId, p.step, p.loss, p.gradNorm,
                                                p.tokensSeen, p.valLoss)
                            }
                            val out = File(context.filesDir, "model_${System.currentTimeMillis()}.lumen")
                            if (session.save(out)) {
                                store.recordModel(expId, out.name, out.absolutePath,
                                                  session.paramCount, out.length())
                            }
                        } finally {
                            running = false
                        }
                    }
                },
            ) { Text("Start training") }

            OutlinedButton(
                enabled = running,
                onClick = { job?.cancel(); running = false },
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
