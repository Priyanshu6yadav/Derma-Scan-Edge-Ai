package com.dermascan.edge.inference

import com.dermascan.edge.domain.*
import kotlin.math.exp
import kotlin.math.ln

object Postprocessing {
    fun scores(logits: FloatArray, malignantIds: IntArray, temperature: Double = 1.0): Scores {
        require(logits.size == 6 && logits.all { it.isFinite() }) { "Invalid model output" }
        require(temperature.isFinite() && temperature > 0)
        val peak = logits.max().toDouble() / temperature
        val probabilities = DoubleArray(logits.size) { exp(logits[it] / temperature - peak) }
        val sum = probabilities.sum()
        for (i in probabilities.indices) probabilities[i] /= sum
        val index = probabilities.indices.maxBy { probabilities[it] }
        val entropy = -probabilities.sumOf { if (it > 0) it * ln(it) else 0.0 } / ln(logits.size.toDouble())
        return Scores(logits.copyOf(), probabilities, index, malignantIds.sumOf { probabilities[it] }, probabilities[index], entropy)
    }
    fun outcome(score: Double, qualityAccepted: Boolean, threshold: Double): Outcome = when {
        !qualityAccepted || !score.isFinite() -> Outcome.UNRESOLVED
        score >= threshold -> Outcome.FLAGGED
        else -> Outcome.NOT_FLAGGED
    }
}
