package ai.lumen.app.engine

/**
 * Ready-made architectures for the model factory.
 *
 * Parameter counts come from the engine's own formula (the same arithmetic as
 * `LumenLiteConfig::approx_param_count`). Time estimates assume a mid-range
 * phone on this engine's measured throughput (~2-3x slower than the 2-vCPU
 * reference machine in docs/HARDWARE.md) and are labelled as estimates.
 */
data class ModelTemplate(
    val id: String,
    val name: String,
    val config: LumenConfig,
    val recommendedSteps: Int,
    val blurb: String,
) {
    val params: Long get() = config.approxParams()

    /** weights + grads + two Adam moments, float32, in MiB. */
    val trainMemMb: Double get() = config.trainingMemoryMb()

    /** Rough wall-clock estimate for [recommendedSteps] on a phone. */
    val estimateText: String
        get() {
            val tokens = recommendedSteps.toDouble() * 16 * 64
            val tokPerSec = 137_000.0 / params.toDouble() * 1200.0  // calibrated on micro
            val minutes = tokens / tokPerSec.coerceAtLeast(1.0) / 60.0
            return when {
                minutes < 1 -> "<1 min"
                minutes < 90 -> "${minutes.toInt()} min"
                else -> "${(minutes / 60).toInt()} h"
            }
        }

    companion object {
        val NANO = ModelTemplate(
            id = "nano",
            name = "NANO",
            config = LumenConfig(vocabSize = 512, dModel = 32, heads = 2, layers = 1, block = 64),
            recommendedSteps = 400,
            blurb = "Small and fast — the pipeline test. Converges in about a minute.",
        )

        /** The configuration behind every number in docs/EXPERIMENTS.md. */
        val MICRO = ModelTemplate(
            id = "micro",
            name = "LUMEN LITE",
            config = LumenConfig(vocabSize = 512, dModel = 64, heads = 4, layers = 2, block = 64),
            recommendedSteps = 1500,
            blurb = "The reference model: 2.34 nats on Shakespeare after 4k steps.",
        )

        val PRO = ModelTemplate(
            id = "pro",
            name = "PRO",
            config = LumenConfig(vocabSize = 512, dModel = 128, heads = 8, layers = 4, block = 64),
            recommendedSteps = 1000,
            blurb = "Deeper and wider. Noticeably better text, still phone-sized.",
        )

        val MAX = ModelTemplate(
            id = "max",
            name = "MAX",
            config = LumenConfig(vocabSize = 512, dModel = 192, heads = 8, layers = 6, block = 64),
            recommendedSteps = 600,
            blurb = "2.8M parameters, ~44 MiB of training state. Use a charger.",
        )

        /** Crosses 100 MiB of training state — the 'big model' option. */
        val ULTRA = ModelTemplate(
            id = "ultra",
            name = "ULTRA",
            config = LumenConfig(vocabSize = 512, dModel = 256, heads = 8, layers = 8, block = 64),
            recommendedSteps = 300,
            blurb = "6.4M parameters, ~98 MiB (103 MB) of training state. Hours, not minutes.",
        )

        val ALL = listOf(NANO, MICRO, PRO, MAX, ULTRA)
        fun byId(id: String): ModelTemplate = ALL.firstOrNull { it.id == id } ?: MICRO
    }
}
