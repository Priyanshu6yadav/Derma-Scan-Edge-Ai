package com.dermascan.edge

import com.dermascan.edge.inference.Postprocessing
import com.dermascan.edge.domain.Outcome
import org.junit.Assert.*
import org.junit.Test

class PostprocessingTest {
    @Test fun stableSoftmaxAndEntropy() {
        val scores = Postprocessing.scores(FloatArray(6) { 10000f }, intArrayOf(1,2,4))
        assertEquals(1.0, scores.probabilities.sum(), 1e-12)
        assertEquals(0.5, scores.malignancy, 1e-12)
        assertEquals(1.0, scores.entropy, 1e-12)
        assertEquals(0, scores.predictedIndex)
    }
    @Test fun decisionsAtBoundaryAndQualityFailure() {
        val threshold = 0.3902595639228821
        assertEquals(Outcome.FLAGGED, Postprocessing.outcome(threshold, true, threshold))
        assertEquals(Outcome.NOT_FLAGGED, Postprocessing.outcome(Math.nextDown(threshold), true, threshold))
        assertEquals(Outcome.UNRESOLVED, Postprocessing.outcome(1.0, false, threshold))
        assertEquals(Outcome.UNRESOLVED, Postprocessing.outcome(Double.NaN, true, threshold))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsNonfiniteOutput() {
        Postprocessing.scores(floatArrayOf(Float.NaN,0f,0f,0f,0f,0f), intArrayOf(1,2,4))
    }
}
