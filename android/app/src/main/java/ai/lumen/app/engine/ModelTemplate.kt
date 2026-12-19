package ai.lumen.app.engine

/**
 * Ready-made architectures ("templates") for the model factory.
 *
 * Each template is a real LUMEN LITE configuration with a measured cost. The
 * numbers are not marketing: they come from `lumen bench` on the 2-vCPU
 * reference machine (see docs/HARDWARE.md) and are scaled down in the comment to
 * what a mid-range phone should expect (~2-3x slower).
 */
data class ModelTemplate(
    val id: String,
    val name: String,
    val config: LumenConfig,
    val recommendedSteps: Int,
    val blurb: String,
) {
    val params: Long get() = config.approxParams()
    val trainMemMb: Double get() = config.trainingMemoryMb()

    companion object {
        /** Tiny; converges in a minute. Use it to check the pipeline works. */
        val NANO = ModelTemplate(
            id = "nano",
            name = "LUMEN NANO",
            config = LumenConfig(vocabSize = 512, dModel = 32, heads = 2, layers = 1, block = 64),
            recommendedSteps = 400,
            blurb = "~31k params · trains in ≈1 min on a phone · rough but fast",
        )

        /**
         * The default. This is the configuration behind every number in
         * docs/EXPERIMENTS.md (2.34 nats on Shakespeare after 4,000 steps).
         */
        val MICRO = ModelTemplate(
            id = "micro",
            name = "LUMEN LITE",
            config = LumenConfig(vocabSize = 512, dModel = 64, heads = 4, layers = 2, block = 64),
            recommendedSteps = 600,
            blurb = "~137k params · trains in ≈10 min on a phone · the reference model",
        )

        /** Wider and deeper; better text, noticeably slower on a phone. */
        val BASE = ModelTemplate(
            id = "base",
            name = "LUMEN BASE",
            config = LumenConfig(vocabSize = 512, dModel = 96, heads = 4, layers = 3, block = 64),
            recommendedSteps = 400,
            blurb = "~391k params · trains in ≈40 min on a phone · best quality here",
        )

        val ALL = listOf(NANO, MICRO, BASE)
        fun byId(id: String): ModelTemplate = ALL.firstOrNull { it.id == id } ?: MICRO
    }
}
