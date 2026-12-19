package ai.lumen.app.engine

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.currentCoroutineContext
import java.io.File
import kotlin.math.exp

/** Architecture of a LUMEN LITE model. Mirrors lumen::LumenLiteConfig. */
data class LumenConfig(
    val vocabSize: Int = 512,
    val dModel: Int = 64,
    val heads: Int = 4,
    val layers: Int = 2,
    val block: Int = 64,
    val mlpMult: Int = 4,
    val dropout: Float = 0f,
    val tieEmbeddings: Boolean = true,
) {
    /** Same formula as LumenLiteConfig::approx_param_count (excludes biases). */
    fun approxParams(): Long {
        val emb = vocabSize.toLong() * dModel + block.toLong() * dModel
        val attn = 4L * dModel * dModel
        val mlp = 2L * mlpMult * dModel * dModel
        val head = if (tieEmbeddings) 0L else dModel.toLong() * vocabSize
        return emb + layers * (attn + mlp + 4L * dModel) + 2L * dModel + head
    }

    /** weights + grads + adam m + adam v, float32 */
    fun trainingMemoryMb(): Double = approxParams() * 16.0 / (1024 * 1024)
}

data class TrainSettings(
    val stepsPerChunk: Int = 10,
    val totalSteps: Int = 600,
    val batchSize: Int = 8,
    val seqLen: Int = 64,
    val learningRate: Float = 3e-3f,
    val gradClip: Float = 1.0f,
)

data class TrainProgress(
    val step: Int,
    val totalSteps: Int,
    val loss: Double,
    val gradNorm: Double,
    val tokensSeen: Long,
    val valLoss: Double? = null,
) {
    val perplexity: Double get() = exp(loss)
}

/**
 * Owns one native session and exposes a coroutine-friendly training loop.
 *
 * Pausing is implicit: the UI cancels the coroutine between chunks, so the
 * session keeps its weights and the loop can resume exactly where it stopped.
 */
/** A native call failed. The message comes from the engine, not from Kotlin. */
class LumenNativeException(val operation: String, detail: String) :
    IllegalStateException(if (detail.isBlank()) "$operation failed" else "$operation: $detail")

class LumenSession(private val config: LumenConfig, seed: Long = 1337L) : AutoCloseable {

    @Volatile
    private var handle: Long

    init {
        // System.loadLibrary failures surface as UnsatisfiedLinkError, which is
        // an Error, not an Exception -- uncaught it kills the process with no
        // message. Convert it into something the UI can print.
        handle = try {
            NativeEngine.create(
                config.vocabSize, config.dModel, config.heads, config.layers,
                config.block, config.mlpMult, config.dropout, config.tieEmbeddings, seed,
            )
        } catch (e: Throwable) {
            throw LumenNativeException("loading liblumen.so", e.message ?: e.toString())
        }
        if (handle == 0L) {
            throw LumenNativeException("creating session", NativeEngine.lastError())
        }
    }

    /** Runs a native call and turns a failure into a readable exception. */
    private inline fun <T> native(operation: String, block: () -> T?): T {
        val value = try {
            block()
        } catch (e: Throwable) {
            throw LumenNativeException(operation, e.message ?: e.toString())
        } ?: throw LumenNativeException(operation, NativeEngine.lastError())
        return value
    }

    val paramCount: Long get() = NativeEngine.paramCount(handle)

    fun loadCorpus(text: String, vocabSize: Int, valFrac: Float = 0.05f): CorpusStats {
        val stats = native("loading corpus") { NativeEngine.loadCorpus(handle, text, vocabSize, valFrac) }
        return CorpusStats(
            trainTokens = stats[0].toInt(),
            valTokens = stats[1].toInt(),
            vocabSize = stats[2].toInt(),
            bytesPerToken = stats[3],
        )
    }

    /**
     * Trains in chunks on the CPU dispatcher. [onProgress] is invoked after
     * every chunk on the main thread; [shouldContinue] lets the UI stop early
     * without losing the session.
     */
    suspend fun train(
        settings: TrainSettings,
        onProgress: (TrainProgress) -> Unit,
    ) = withContext(Dispatchers.Default) {
        var step = 0
        while (step < settings.totalSteps) {
            currentCoroutineContext().ensureActive()
            val chunk = minOf(settings.stepsPerChunk, settings.totalSteps - step)
            // A failure here used to exit the loop silently; it now reports the
            // engine's message so the UI can show why training stopped.
            val r = native("training") {
                NativeEngine.trainChunk(
                    handle, chunk, settings.batchSize, settings.seqLen,
                    settings.learningRate, settings.gradClip, settings.totalSteps,
                )
            }
            step = r[2].toInt()

            val valLoss = if (step % 100 < settings.stepsPerChunk) {
                NativeEngine.validate(handle, settings.batchSize, settings.seqLen, 4)
                    .takeIf { it >= 0.0 }
            } else null

            withContext(Dispatchers.Main) {
                onProgress(
                    TrainProgress(
                        step = step,
                        totalSteps = settings.totalSteps,
                        loss = r[0],
                        gradNorm = r[1],
                        tokensSeen = r[3].toLong(),
                        valLoss = valLoss,
                    )
                )
            }
        }
    }

    fun validate(batch: Int = 8, seq: Int = 64, maxBatches: Int = 6): Double =
        NativeEngine.validate(handle, batch, seq, maxBatches)

    fun generate(prompt: String, maxTokens: Int = 300, temperature: Float = 0.8f,
                 topK: Int = 40, seed: Long = 7L): String =
        native("generating text") {
            NativeEngine.generate(handle, prompt, maxTokens, temperature, topK, seed)
        }

    fun save(file: File): Boolean = NativeEngine.save(handle, file.absolutePath)
    fun load(file: File): Boolean = NativeEngine.load(handle, file.absolutePath)

    /**
     * Weight-only quantisation. The weights are replaced by their dequantised
     * reconstruction, so [validate] afterwards measures the real accuracy cost.
     * Returns null if the native call failed.
     */
    fun quantize(bits: Int = 8): QuantReport? = NativeEngine.quantize(handle, bits)?.let {
        QuantReport(
            matrices = it[0].toInt(), meanRelError = it[1], maxRelError = it[2],
            f32Mb = it[3], int8Mb = it[4],
        )
    }

    /** Single-file, self-contained model package. Returns bytes written or -1. */
    fun exportPackage(file: File): Long = NativeEngine.exportModel(handle, file.absolutePath)

    /** Loads a package produced by [exportPackage] on any device. */
    fun importPackage(file: File): Boolean = NativeEngine.importModel(handle, file.absolutePath)

    fun bench(matmulSize: Int = 128, iters: Int = 3): BenchResult? =
        NativeEngine.bench(handle, matmulSize, iters)?.let {
            BenchResult(
                matmulMs = it[0], matmulGflops = it[1], forwardMs = it[2],
                tokensPerSecond = it[3], trainingMemMb = it[4], rssMb = it[5],
            )
        }

    override fun close() {
        if (handle != 0L) {
            NativeEngine.destroy(handle)
            handle = 0L
        }
    }
}

data class CorpusStats(
    val trainTokens: Int,
    val valTokens: Int,
    val vocabSize: Int,
    val bytesPerToken: Double,
)

data class QuantReport(
    val matrices: Int,
    val meanRelError: Double,
    val maxRelError: Double,
    val f32Mb: Double,
    val int8Mb: Double,
)

data class BenchResult(
    val matmulMs: Double,
    val matmulGflops: Double,
    val forwardMs: Double,
    val tokensPerSecond: Double,
    val trainingMemMb: Double,
    val rssMb: Double,
)
