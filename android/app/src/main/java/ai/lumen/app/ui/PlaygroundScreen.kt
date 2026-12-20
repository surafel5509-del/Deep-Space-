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
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import ai.lumen.app.engine.LumenSession
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Local sampling playground. This is a *language model sampler*, not an
 * assistant: it continues the text you give it. The screen says so, because
 * implying instruction-following the model does not have would be exactly the
 * claim this project avoids.
 */
@Composable
fun PlaygroundScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var prompt by remember { mutableStateOf("ROMEO:") }
    var output by remember { mutableStateOf("") }
    var temperature by remember { mutableFloatStateOf(0.8f) }
    var maxTokens by remember { mutableIntStateOf(220) }
    var busy by remember { mutableStateOf(false) }
    var models by remember { mutableStateOf(checkpoints(context)) }
    var chosen by remember { mutableStateOf<File?>(models.firstOrNull()) }

    Column(
        modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Local sampling", style = MaterialTheme.typography.titleLarge)
        Text(
            "Your weights, your device, no network. The model continues the text — " +
                "it does not follow instructions or know facts.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Checkpoint", style = MaterialTheme.typography.titleSmall)
                if (models.isEmpty()) {
                    Text("Train a model first — the Train tab saves one automatically.",
                         style = MaterialTheme.typography.bodySmall)
                }
                models.take(6).forEach { f ->
                    FilterChip(
                        selected = chosen?.absolutePath == f.absolutePath,
                        onClick = { chosen = f },
                        label = { Text("${f.name} · %.1f MiB".format(f.length() / 1048576.0)) },
                    )
                }
            }
        }

        OutlinedTextField(
            value = prompt, onValueChange = { prompt = it },
            label = { Text("Prompt") }, modifier = Modifier.fillMaxWidth(),
        )

        Text("temperature %.2f · %d tokens".format(temperature, maxTokens),
             style = MaterialTheme.typography.bodySmall)
        Slider(
            value = temperature, onValueChange = { temperature = it },
            valueRange = 0.1f..1.5f,
        )
        Slider(
            value = maxTokens.toFloat(),
            onValueChange = { maxTokens = it.toInt() },
            valueRange = 40f..600f,
        )

        Button(
            enabled = !busy && chosen != null,
            onClick = {
                val file = chosen ?: return@Button
                busy = true
                output = "sampling…"
                scope.launch {
                    output = withContext(Dispatchers.Default) {
                        // Opened for this request and closed immediately: there is
                        // no background model process holding memory.
                        val session = LumenSession(ai.lumen.app.engine.ModelTemplate.MICRO.config)
                        try {
                            if (!session.load(file)) "Failed to load ${file.name}"
                            else session.generate(prompt, maxTokens, temperature, 40)
                        } catch (e: Throwable) {
                            "sampling failed: ${e.message}"
                        } finally {
                            session.close()
                        }
                    }
                    busy = false
                }
            },
        ) { Text(if (busy) "Sampling…" else "Generate") }

        if (output.isNotEmpty()) {
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surfaceVariant,
                ),
            ) {
                Text(
                    output.removePrefix(prompt),
                    modifier = Modifier.padding(16.dp),
                    style = MaterialTheme.typography.bodyMedium,
                    fontFamily = FontFamily.Monospace,
                )
            }
        }
    }
}

private fun checkpoints(context: android.content.Context): List<File> =
    context.filesDir.listFiles()
        ?.filter { it.name.endsWith(".lumen") }
        ?.sortedByDescending { it.lastModified() }
        ?: emptyList()
