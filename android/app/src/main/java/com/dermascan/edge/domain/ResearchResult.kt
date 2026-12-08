package com.dermascan.edge.domain

data class QualityMetrics(val sharpness: Double, val brightness: Double, val darkFraction: Double, val brightFraction: Double) {
    fun reasons(config: DeploymentConfig): List<String> = buildList {
        if (!sharpness.isFinite() || !brightness.isFinite() || !darkFraction.isFinite() || !brightFraction.isFinite()) add("Invalid quality measurements")
        if (sharpness < config.minSharpness) add("Image sharpness is below the frozen threshold")
        if (darkFraction > config.maxDarkFraction) add("Too many dark pixels")
        if (brightFraction > config.maxBrightFraction) add("Too many bright pixels")
    }
    fun accepted(config: DeploymentConfig) = reasons(config).isEmpty()
}
enum class Outcome { FLAGGED, NOT_FLAGGED, UNRESOLVED }
data class Scores(val logits: FloatArray, val probabilities: DoubleArray, val predictedIndex: Int,
                  val malignancy: Double, val confidence: Double, val entropy: Double)
data class Timings(val decodeMs: Double, val preprocessingMs: Double, val qualityMs: Double,
                   val inferenceMs: Double, val postprocessingMs: Double, val totalMs: Double)
data class ResearchResult(val scores: Scores, val quality: QualityMetrics, val outcome: Outcome,
                          val timings: Timings, val version: String)
