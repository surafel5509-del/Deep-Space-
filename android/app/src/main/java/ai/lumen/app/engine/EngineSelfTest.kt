package ai.lumen.app.engine

/**
 * Runs the whole engine (load library, build a model, tokenize, train a few
 * steps, generate) and reports the result.
 *
 * This exists because a device-only failure used to be invisible: the app died
 * with no message. A self-test that prints its own error turns "it crashes" into
 * "loadCorpus: vocab_size must exceed the 256 byte tokens", which is actionable.
 */
object EngineSelfTest {

    data class Result(val ok: Boolean, val message: String, val millis: Long)

    suspend fun run(): Result {
        val started = System.nanoTime()
        fun elapsed() = (System.nanoTime() - started) / 1_000_000
        return try {
            val session = LumenSession(ModelTemplate.NANO.config, seed = 99L)
            try {
                val text = "the quick brown fox jumps over the lazy dog. " +
                    "LUMEN trains language models on the phone itself. ".repeat(40)
                val stats = session.loadCorpus(text, 300, 0.1f)
                session.train(
                    TrainSettings(
                        totalSteps = 4, batchSize = 4, seqLen = 32, stepsPerChunk = 4,
                        learningRate = 3e-3f,
                    ),
                ) { }
                val sample = session.generate("the quick", maxTokens = 12, temperature = 0.7f)
                Result(
                    ok = true,
                    message = "loaded · ${stats.vocabSize} tokens in vocab · " +
                        "${stats.trainTokens} train tokens · trained 4 steps · " +
                        "generated ${sample.length} chars",
                    millis = elapsed(),
                )
            } finally {
                session.close()
            }
        } catch (e: Throwable) {
            Result(false, e.message ?: e.toString(), elapsed())
        }
    }
}
