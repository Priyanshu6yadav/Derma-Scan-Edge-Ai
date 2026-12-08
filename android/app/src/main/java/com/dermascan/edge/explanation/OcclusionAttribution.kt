package com.dermascan.edge.explanation

import com.dermascan.edge.domain.DeploymentConfig
import com.dermascan.edge.inference.Postprocessing
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** Experimental, signed target-probability changes; not Grad-CAM or lesion segmentation. */
data class OcclusionMap(
    val targetIndex: Int,
    val baselineScore: Double,
    val signedScoreDrops: DoubleArray,
    val gridSize: Int = 7,
    val patchSize: Int = 32,
    val modelCalls: Int = 50
)

/**
 * Gray-patch occlusion of the frozen 224x224 NCHW input. One original prediction
 * and 49 occluded predictions; independent of ordinary inference. Caller must run
 * this on a background dispatcher. Cancellation is checked between model calls.
 * Negative drops are retained, indicating that occlusion increased target score.
 */
object OcclusionAttribution {
    suspend fun compute(
        input: FloatArray,
        config: DeploymentConfig,
        predict: suspend (FloatArray) -> FloatArray
    ): OcclusionMap {
        require(config.imageSize == 224 && input.size == 3 * 224 * 224) { "Expected frozen 224x224 NCHW input" }
        require(input.all { it.isFinite() }) { "Input contains non-finite values" }
        currentCoroutineContext().ensureActive()
        val original = Postprocessing.scores(predict(input), config.malignantClassIds, config.temperature)
        val target = original.predictedIndex
        val baseline = original.probabilities[target]
        val plane = config.imageSize * config.imageSize
        val fill = FloatArray(3) { channel ->
            (config.paddingColor[channel].toFloat() / config.pixelScale - config.mean[channel]) / config.std[channel]
        }
        val working = input.copyOf()
        val drops = DoubleArray(49)
        for (row in 0 until 7) for (column in 0 until 7) {
            currentCoroutineContext().ensureActive()
            input.copyInto(working)
            for (channel in 0 until 3) for (y in row * 32 until (row + 1) * 32) {
                java.util.Arrays.fill(working, channel * plane + y * 224 + column * 32,
                    channel * plane + y * 224 + (column + 1) * 32, fill[channel])
            }
            val occluded = Postprocessing.scores(predict(working), config.malignantClassIds, config.temperature)
            drops[row * 7 + column] = baseline - occluded.probabilities[target]
        }
        currentCoroutineContext().ensureActive()
        return OcclusionMap(target, baseline, drops)
    }
}
