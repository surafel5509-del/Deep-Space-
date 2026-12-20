package ai.lumen.app.engine

/**
 * Raw JNI surface. Every method here maps 1:1 to a function in
 * app/src/main/cpp/lumen_jni.cpp; nothing in this file contains logic.
 *
 * The native side keeps one session per handle (a `long`). Sessions own the
 * model, optimizer, tokenizer and datasets, so the Kotlin layer only moves
 * small arrays across the boundary.
 */
object NativeEngine {
    init {
        System.loadLibrary("lumen")
    }

    external fun version(): String

    /** Worker threads for the matmuls; <= 0 restores the automatic choice. */
    external fun setThreads(n: Int)

    // ---- GGUF (Llama architecture) -------------------------------------
    external fun ggufOpen(path: String, nCtx: Int): Long
    external fun ggufDescribe(handle: Long): String?
    external fun ggufGenerate(
        handle: Long, prompt: String, maxTokens: Int, temperature: Float, topK: Int, seed: Long,
    ): String?
    external fun ggufStats(handle: Long): DoubleArray?
    external fun ggufClose(handle: Long)

    /**
     * Message from the last native failure, or "" if the last call succeeded.
     * The C++ side never lets an exception cross the boundary (an uncaught one
     * terminates the process), so failures arrive here instead of as a crash.
     */
    external fun lastError(): String

    external fun create(
        vocab: Int, dModel: Int, heads: Int, layers: Int, block: Int, mlp: Int,
        dropout: Float, tieEmbeddings: Boolean, seed: Long,
    ): Long

    external fun destroy(handle: Long)
    external fun paramCount(handle: Long): Long

    /** Returns [trainTokens, valTokens, vocabSize, bytesPerToken]. */
    external fun loadCorpus(
        handle: Long, text: String, vocabSize: Int, valFrac: Float,
    ): DoubleArray?

    /** Returns [loss, gradNorm, step, tokensSeen]. */
    external fun trainChunk(
        handle: Long, steps: Int, batch: Int, seqLen: Int, lr: Float,
        gradClip: Float, totalSteps: Int,
    ): DoubleArray?

    external fun validate(
        handle: Long, batch: Int, seqLen: Int, maxBatches: Int,
    ): Double

    external fun generate(
        handle: Long, prompt: String, maxTokens: Int, temperature: Float, topK: Int, seed: Long,
    ): String

    external fun save(handle: Long, path: String): Boolean
    external fun load(handle: Long, path: String): Boolean

    /** Returns [matmulMs, matmulGflops, forwardMs, tokensPerSecond, trainMemMb, rssMb]. */
    external fun bench(handle: Long, matmulSize: Int, iters: Int): DoubleArray?

    /** Returns [matrices, meanRelError, maxRelError, f32Mb, int8Mb]. */
    external fun quantize(handle: Long, bits: Int): DoubleArray?

    /** Writes a single-file `.lumenpkg` (tokenizer + weights + config); bytes or -1. */
    external fun exportModel(handle: Long, path: String): Long

    /** Loads a `.lumenpkg` into a live session, replacing its model. */
    external fun importModel(handle: Long, path: String): Boolean
}
