package ai.lumen.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import ai.lumen.app.engine.LumenConfig
import ai.lumen.app.engine.LumenSession
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Chat-like playground for local sampling. This is a *language model sampler*,
 * not an assistant: it continues the text you give it. The UI says so, because
 * implying conversational understanding the model does not have would be
 * exactly the kind of claim this project avoids.
 */
@Composable
fun PlaygroundScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var prompt by remember { mutableStateOf("ROMEO:") }
    var output by remember { mutableStateOf("") }
    var temperature by remember { mutableFloatStateOf(0.8f) }
    var busy by remember { mutableStateOf(false) }

    Column(
        modifier.fillMaxSize().padding(16.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text("Local sampling playground", style = MaterialTheme.typography.titleLarge)
        Text(
            "The model continues your text using the weights trained on this device. " +
                "It does not follow instructions, answer questions, or know facts.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        OutlinedTextField(
            value = prompt, onValueChange = { prompt = it },
            label = { Text("Prompt") }, modifier = Modifier.fillMaxWidth(),
        )

        Text("temperature %.2f".format(temperature))
        Slider(
            value = temperature, onValueChange = { temperature = it },
            valueRange = 0.1f..1.5f,
        )

        Button(
            enabled = !busy,
            onClick = {
                busy = true
                scope.launch {
                    output = withContext(Dispatchers.Default) {
                        val modelFile = File(context.filesDir).listFiles()
                            ?.filter { it.name.endsWith(".lumen") }
                            ?.maxByOrNull { it.lastModified() }
                        if (modelFile == null) {
                            "No trained model yet. Train one on the Train tab first."
                        } else {
                            // A session is opened just for inference and closed
                            // immediately; there is no background model process.
                            val session = LumenSession(LumenConfig())
                            try {
                                if (!session.load(modelFile)) {
                                    "Failed to load ${modelFile.name}"
                                } else {
                                    session.generate(prompt, 200, temperature, 40)
                                }
                            } finally {
                                session.close()
                            }
                        }
                    }
                    busy = false
                }
            },
        ) { Text(if (busy) "Sampling..." else "Generate") }

        if (output.isNotEmpty()) {
            Text(output, style = MaterialTheme.typography.bodyMedium)
        }
    }
}
