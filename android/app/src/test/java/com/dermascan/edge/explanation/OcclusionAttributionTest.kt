package com.dermascan.edge.explanation

import com.dermascan.edge.domain.DeploymentConfig
import kotlinx.coroutines.*
import org.junit.Assert.*
import org.junit.Test

class OcclusionAttributionTest {
    private fun config() = DeploymentConfig(
        "dermascan_mixed.onnx", "0".repeat(64), "test", "image", "logits",
        listOf("ACK","BCC","MEL","NEV","SCC","SEK"), intArrayOf(1,2,4),224,
        floatArrayOf(.485f,.456f,.406f),floatArrayOf(.229f,.224f,.225f),intArrayOf(128,128,128),255f,
        .3902595639228821,1.0,13.274421334266663,0.0,.025
    )
    @Test fun allPatchesCoveredAndInputUnchanged() = runBlocking {
        val input=FloatArray(3*224*224) { 1f }; val original=input.copyOf()
        var calls=0
        val map=OcclusionAttribution.compute(input,config()) { tensor ->
            calls++
            floatArrayOf((tensor.sumOf { it.toDouble() }/100000).toFloat(),0f,0f,0f,0f,0f)
        }
        assertEquals(50,calls);assertEquals(0,map.targetIndex)
        assertEquals(49,map.signedScoreDrops.size)
        assertTrue(map.signedScoreDrops.all { it > 0 })
        assertTrue(map.signedScoreDrops.all { kotlin.math.abs(it-map.signedScoreDrops[0]) < 1e-10 })
        assertArrayEquals(original,input,0f)
    }
    @Test fun scoreIncreasesRetainNegativeSign() = runBlocking {
        val map=OcclusionAttribution.compute(FloatArray(3*224*224) { 1f },config()) { tensor ->
            floatArrayOf((5-tensor.sumOf { it.toDouble() }/100000).toFloat(),0f,0f,0f,0f,0f)
        }
        assertTrue(map.signedScoreDrops.all { it < 0 })
    }
    @Test fun cancellationStopsFurtherModelCalls() = runBlocking {
        var calls=0
        val job=launch(start=CoroutineStart.UNDISPATCHED) {
            OcclusionAttribution.compute(FloatArray(3*224*224),config()) {
                calls++
                if (calls==3) currentCoroutineContext().cancel()
                floatArrayOf(1f,0f,0f,0f,0f,0f)
            }
        }
        job.join()
        assertTrue(job.isCancelled)
        assertEquals(3,calls)
    }
}
