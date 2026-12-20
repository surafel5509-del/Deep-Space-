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
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import ai.lumen.app.engine.GgufDownloader
import ai.lumen.app.engine.GgufSession
import ai.lumen.app.engine.HardwareProfile
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private data class Turn(val fromUser: Boolean, val text: String)

/**
 * Chat with a downloaded GGUF checkpoint (SmolLM2-135M-Instruct by default).
 *
 * Everything runs on the device: prompt formatting follows the model's chat
 * template, and the weights are loaded only while this screen is visible.
 * The copy is deliberately plain about what a 135M-parameter model is.
 */
@Composable
fun ChatScreen(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val turns = remember { mutableStateListOf<Turn>() }
    var input by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("no model loaded") }
    var session by remember { mutableStateOf<GgufSession?>(null) }
    var loadedFile by remember { mutableStateOf<File?>(null) }
    var maxTokens by remember { mutableIntStateOf(96) }
    var temperature by remember { mutableFloatStateOf(0.6f) }
    var stats by remember { mutableStateOf("") }
    var error by remember { mutableStateOf<String?>(null) }

    val ggufFiles = remember { GgufDownloader.localModels(context) }
    var chosenFile by remember { mutableStateOf<File?>(ggufFiles.firstOrNull()) }
    var contextTokens by remember { mutableIntStateOf(512) }

    // A 90 MiB model should not outlive the screen. GgufSession defers the free
    // if a generation is still running, so leaving mid-answer cannot crash.
    DisposableEffect(Unit) {
        onDispose {
            session?.close()
            session = null
        }
    }

    fun ensureLoaded(): GgufSession? {
        session?.let { return it }
        val file = chosenFile ?: ggufFiles.firstOrNull()
        if (file == null) {
            error = "No GGUF file yet — download or import one on the Models tab first."
            return null
        }
        // Refuse before the allocator does: weights + KV cache must fit in free RAM
        // with headroom for the rest of the app. A refusal here is a message; an
        // allocation failure inside the engine is an OOM kill on some devices.
        val neededMb = file.length() / 1048576 + contextTokens / 12 + 64
        val freeMb = runCatching { HardwareProfile.read(context).availableRamMb }
            .getOrDefault(Long.MAX_VALUE)
        if (neededMb > freeMb) {
            error = "Needs ~${neededMb} MiB (model + KV cache) but only ${freeMb} MiB is free. " +
                "Close other apps, or reduce the context below."
            return null
        }
        return runCatching { GgufSession.open(file, contextTokens) }
            .onFailure { error = "could not load ${file.name}: ${it.message}" }
            .getOrNull()
            ?.also {
                session = it
                loadedFile = file
                status = "${file.name} · %.0f MiB · ${it.describe}"
                    .format(file.length() / 1048576.0)
            }
    }

    fun prompt(history: List<Turn>, message: String): String = buildString {
        append("<|im_start|>system\n")
        append("You are a helpful assistant running entirely on the user's phone. ")
        append("Answer in one or two short sentences.<|im_end|>\n")
        history.takeLast(6).forEach { t ->
            append(if (t.fromUser) "<|im_start|>user\n" else "<|im_start|>assistant\n")
            append(t.text).append("<|im_end|>\n")
        }
        append("<|im_start|>user\n").append(message).append("<|im_end|>\n")
        append("<|im_start|>assistant\n")
    }

    Column(
        modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text("Chat with a local model", style = MaterialTheme.typography.titleLarge)
        Text(
            "SmolLM2-135M-Instruct, Q2_K, running on this device's CPU through LUMEN's own " +
                "GGUF engine. It is a 135-million-parameter model: expect short, imperfect " +
                "answers, and no access to the internet.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Card(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(if (busy) "working…" else status, style = MaterialTheme.typography.labelMedium)
                if (ggufFiles.isEmpty()) {
                    Text(
                        "Download SmolLM2 from Models → Sample model download.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                if (ggufFiles.size > 1) {
                    Text("Model", style = MaterialTheme.typography.labelSmall)
                    ggufFiles.take(5).forEach { f ->
                        FilterChip(
                            selected = (chosenFile ?: ggufFiles.first()).absolutePath == f.absolutePath,
                            enabled = !busy,
                            onClick = { chosenFile = f },
                            label = { Text(f.name, style = MaterialTheme.typography.labelSmall) },
                        )
                    }
                }
                Text(
                    "Context: $contextTokens positions (≈${contextTokens / 12} MiB KV cache)",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(256, 512, 1024).forEach { n ->
                        FilterChip(
                            selected = contextTokens == n,
                            enabled = !busy && session == null,
                            onClick = { contextTokens = n },
                            label = { Text("$n") },
                        )
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        enabled = !busy && ggufFiles.isNotEmpty(),
                        onClick = {
                            error = null
                            busy = true
                            scope.launch {
                                val file = chosenFile ?: ggufFiles.first()
                                status = withContext(Dispatchers.Default) {
                                    runCatching { GgufSession.open(file, contextTokens) }.fold(
                                        onSuccess = {
                                            session = it
                                            loadedFile = file
                                            "loaded ${file.name} · ${it.describe}"
                                        },
                                        onFailure = { "load failed: ${it.message}" },
                                    )
                                }
                                busy = false
                            }
                        },
                    ) { Text("Load model") }
                    OutlinedButton(
                        enabled = !busy && session != null,
                        onClick = {
                            session?.close()
                            session = null
                            status = "model unloaded"
                            stats = ""
                        },
                    ) { Text("Unload") }
                }
            }
        }

        error?.let {
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.errorContainer,
                ),
            ) {
                Text(
                    it,
                    modifier = Modifier.padding(14.dp),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onErrorContainer,
                )
            }
        }

        turns.forEach { turn ->
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(
                    containerColor = if (turn.fromUser) MaterialTheme.colorScheme.primaryContainer
                    else MaterialTheme.colorScheme.surfaceVariant,
                ),
            ) {
                Text(
                    turn.text,
                    modifier = Modifier.padding(14.dp),
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
        }

        if (busy) {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                CircularProgressIndicator(Modifier.padding(4.dp))
                Text(
                    "generating up to $maxTokens tokens — a phone manages a few tokens per second",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        OutlinedTextField(
            value = input,
            onValueChange = { input = it },
            label = { Text("Message") },
            modifier = Modifier.fillMaxWidth(),
        )
        Text("max %d tokens · temperature %.2f".format(maxTokens, temperature),
             style = MaterialTheme.typography.labelSmall)
        Slider(value = maxTokens.toFloat(), onValueChange = { maxTokens = it.toInt() },
               valueRange = 32f..256f)
        Slider(value = temperature, onValueChange = { temperature = it }, valueRange = 0.1f..1.2f)

        Text(
            if (maxTokens > 128) {
                "A $maxTokens-token reply can take minutes on a phone; start smaller."
            } else {
                "Rough guide: expect a few tokens per second on a mid-range phone."
            },
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Button(
            enabled = !busy && input.isNotBlank(),
            onClick = {
                val message = input.trim()
                val s = ensureLoaded() ?: return@Button
                error = null
                input = ""
                busy = true
                turns.add(Turn(true, message))
                val history = turns.toList()
                scope.launch {
                    val started = System.currentTimeMillis()
                    val result = withContext(Dispatchers.Default) {
                        runCatching {
                            @Suppress("TooGenericExceptionCaught")
                            val text = s.generate(
                                prompt = prompt(history.dropLast(1), message),
                                maxTokens = maxTokens,
                                temperature = temperature,
                                topK = 40,
                                seed = System.nanoTime(),
                            )
                            val st = s.stats()
                            text.trim() to st
                        }
                    }
                    result.fold(
                        onSuccess = { (text, st) ->
                            turns.add(Turn(false, text.ifBlank { "(the model produced no text)" }))
                            stats = "%.1f tok/s · %d prompt + %d generated · %.1f s".format(
                                st.tokensPerSecond, st.promptTokens, st.generatedTokens,
                                (System.currentTimeMillis() - started) / 1000.0,
                            )
                        },
                        onFailure = { turns.add(Turn(false, "failed: ${it.message}")); },
                    )
                    busy = false
                }
            },
        ) { Text("Send") }

        if (stats.isNotEmpty()) {
            Text(stats, style = MaterialTheme.typography.labelSmall,
                 color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        when {
            session == null -> {
                Text(
                    "Prompt template: <|im_start|>system … <|im_start|>user … " +
                        "<|im_start|>assistant, exactly as SmolLM2-Instruct expects.",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            else -> {
                Text(
                    "The model stays in memory while this tab is open (≈90 MiB) and is " +
                        "closed when you leave it.",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}
