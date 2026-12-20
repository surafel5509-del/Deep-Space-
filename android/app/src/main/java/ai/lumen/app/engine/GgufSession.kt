package ai.lumen.app.engine

import java.io.File

/**
 * A loaded GGUF checkpoint.
 *
 * Two concurrency rules, both learned the hard way from the shape of this API:
 *
 *  * **Closing while generating must not free the weights.** `close()` is called
 *    from Compose's `onDispose` when the user leaves the Chat tab, and generation
 *    runs on a background thread for tens of seconds. Deleting the native model
 *    under a running call is a use-after-free, i.e. a process crash with no Java
 *    stack trace. So handles are reference counted: a close during a call is
 *    deferred until the call returns.
 *  * **Calls are serialised.** The engine keeps a KV cache and scratch buffers per
 *    model, so two overlapping `generate` calls on one handle would corrupt it.
 *
 * Both are cheap: one mutex for the counter, one for the calls.
 */
class GgufSession private constructor(private var handle: Long) : AutoCloseable {

    data class Stats(val promptTokens: Int, val generatedTokens: Int, val tokensPerSecond: Double)

    private val stateLock = Any()
    private val callLock = Any()
    private var inFlight = 0
    private var closeRequested = false

    val describe: String
        get() = synchronized(callLock) {
            if (synchronized(stateLock) { handle == 0L }) {
                "unavailable"
            } else {
                val h = begin()
                try {
                    NativeEngine.ggufDescribe(h) ?: "unavailable"
                } finally {
                    end()
                }
            }
        }

    val isOpen: Boolean
        get() = synchronized(stateLock) { handle != 0L && !closeRequested }

    fun generate(
        prompt: String,
        maxTokens: Int = 128,
        temperature: Float = 0.7f,
        topK: Int = 40,
        seed: Long = 1234L,
    ): String = synchronized(callLock) {
        val h = begin()
        try {
            NativeEngine.ggufGenerate(h, prompt, maxTokens, temperature, topK, seed)
                ?: error("generation failed: ${NativeEngine.lastError()}")
        } finally {
            end()
        }
    }

    fun stats(): Stats = synchronized(callLock) {
        val h = begin()
        try {
            val raw = NativeEngine.ggufStats(h)
            if (raw == null) {
                Stats(0, 0, 0.0)
            } else {
                Stats(raw[0].toInt(), raw[1].toInt(), raw.getOrElse(2) { 0.0 })
            }
        } finally {
            end()
        }
    }

    private fun begin(): Long = synchronized(stateLock) {
        val h = handle
        check(h != 0L) { "this GGUF session is closed" }
        inFlight++
        h
    }

    private fun end() {
        val freeNow = synchronized(stateLock) {
            inFlight--
            closeRequested && inFlight == 0 && handle != 0L
        }
        if (freeNow) freeHandle()
    }

    /** Frees the native model exactly once. */
    private fun freeHandle() {
        val h = synchronized(stateLock) {
            val value = handle
            handle = 0L
            value
        }
        if (h != 0L) NativeEngine.ggufClose(h)
    }

    override fun close() {
        val freeNow = synchronized(stateLock) {
            closeRequested = true
            inFlight == 0 && handle != 0L
        }
        if (freeNow) freeHandle()
    }

    companion object {
        /**
         * Opens a GGUF file. Throws with the engine's reason if it cannot be used.
         *
         * [contextTokens] bounds the KV cache: 512 positions is ~22 MiB for
         * SmolLM2-135M, 256 is half that and plenty for short answers.
         */
        fun open(file: File, contextTokens: Int = 512): GgufSession {
            val handle = NativeEngine.ggufOpen(file.absolutePath, contextTokens)
            if (handle == 0L) {
                error("could not load ${file.name}: ${NativeEngine.lastError()}")
            }
            return GgufSession(handle)
        }
    }
}
