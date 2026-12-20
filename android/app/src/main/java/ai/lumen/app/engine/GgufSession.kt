package ai.lumen.app.engine

import java.io.File

/**
 * A loaded GGUF checkpoint.
 *
 * The weights live in native memory (~90 MiB for SmolLM2-135M Q2_K), so this is
 * opened only when the user asks for text and closed as soon as the answer is
 * in. `usefd`-style zero-copy is not used: the file is read into RAM once, which
 * keeps generation predictable while other apps are competing for storage.
 */
class GgufSession private constructor(private var handle: Long) : AutoCloseable {

    data class Stats(val promptTokens: Int, val generatedTokens: Int, val tokensPerSecond: Double)

    val describe: String
        get() = NativeEngine.ggufDescribe(handle) ?: "unavailable"

    fun generate(
        prompt: String,
        maxTokens: Int = 128,
        temperature: Float = 0.7f,
        topK: Int = 40,
        seed: Long = 1234L,
    ): String {
        if (handle == 0L) throw IllegalStateException("this GGUF session is closed")
        return NativeEngine.ggufGenerate(handle, prompt, maxTokens, temperature, topK, seed)
            ?: error("generation failed: ${NativeEngine.lastError()}")
    }

    fun stats(): Stats {
        val raw = NativeEngine.ggufStats(handle) ?: return Stats(0, 0, 0.0)
        return Stats(raw[0].toInt(), raw[1].toInt(), raw.getOrElse(2) { 0.0 })
    }

    override fun close() {
        if (handle != 0L) {
            NativeEngine.ggufClose(handle)
            handle = 0L
        }
    }

    companion object {
        /** Opens a GGUF file. Throws with the engine's reason if it cannot be used. */
        fun open(file: File): GgufSession {
            val handle = NativeEngine.ggufOpen(file.absolutePath)
            if (handle == 0L) {
                error("could not load ${file.name}: ${NativeEngine.lastError()}")
            }
            return GgufSession(handle)
        }
    }
}
