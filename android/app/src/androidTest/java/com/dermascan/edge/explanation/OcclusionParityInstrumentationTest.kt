package com.dermascan.edge.explanation

import android.os.Build
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.dermascan.edge.inference.OfflineEngine
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs

/** Local development-only attribution check; test APK contains private fixtures. */
@RunWith(AndroidJUnit4::class)
class OcclusionParityInstrumentationTest {
    @Test fun frozenOcclusionMatchesPythonDevelopmentReferences() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val assets = instrumentation.context.assets
        val target = instrumentation.targetContext
        val manifest = JSONObject(assets.open("manifest.json").bufferedReader().use { it.readText() })
        val reference = JSONObject(assets.open("occlusion_reference.json").bufferedReader().use { it.readText() })
        val imageRecords = manifest.getJSONArray("records")
        val references = reference.getJSONArray("records")
        val records = JSONArray()
        var maxError = 0.0
        var allPass = true
        OfflineEngine(target.assets).use { engine ->
            assertEquals(engine.config.sha256, reference.getString("model_sha256"))
            for (index in 0 until references.length()) {
                val expected = references.getJSONObject(index)
                val id = expected.getString("id")
                val image = (0 until imageRecords.length()).map { imageRecords.getJSONObject(it) }
                    .first { it.getString("id") == id }
                val bytes = assets.open(image.getString("input_file")).use { it.readBytes() }
                val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                val input = FloatArray(buffer.remaining()).also { buffer.get(it) }
                val start = SystemClock.elapsedRealtimeNanos()
                val result = OcclusionAttribution.compute(input, engine.config) { engine.predict(it) }
                val elapsed = (SystemClock.elapsedRealtimeNanos() - start) / 1e6
                assertEquals("$id target", expected.getInt("target_class_id"), result.targetIndex)
                assertEquals("$id baseline", expected.getDouble("target_score"), result.baselineScore, 0.0001)
                val gold = expected.getJSONArray("signed_score_drops")
                val error = (0 until 49).maxOf { cell ->
                    abs(result.signedScoreDrops[cell] - gold.getJSONArray(cell / 7).getDouble(cell % 7))
                }
                maxError = maxOf(maxError, error)
                val worstCell = (0 until 49).maxBy { cell ->
                    abs(result.signedScoreDrops[cell] - gold.getJSONArray(cell / 7).getDouble(cell % 7))
                }
                val masked = input.copyOf()
                val fill = FloatArray(3) { channel ->
                    (engine.config.paddingColor[channel].toFloat() / engine.config.pixelScale - engine.config.mean[channel]) / engine.config.std[channel]
                }
                for (channel in 0 until 3) for (y in (worstCell / 7) * 32 until (worstCell / 7 + 1) * 32) {
                    java.util.Arrays.fill(masked, channel * 224 * 224 + y * 224 + (worstCell % 7) * 32,
                        channel * 224 * 224 + y * 224 + (worstCell % 7 + 1) * 32, fill[channel])
                }
                val maskedBuffer = ByteBuffer.allocate(masked.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                masked.forEach { maskedBuffer.putFloat(it) }
                val maskedHash = MessageDigest.getInstance("SHA-256").digest(maskedBuffer.array()).joinToString("") { "%02x".format(it) }
                val maskedLogits = engine.predict(masked)
                records.put(JSONObject().put("id", id).put("max_signed_score_error", error)
                    .put("elapsed_ms", elapsed).put("calls", result.modelCalls)
                    .put("actual_signed_drops", JSONArray(result.signedScoreDrops.toList()))
                    .put("worst_cell", worstCell).put("masked_input_sha256", maskedHash)
                    .put("masked_logits", JSONArray(maskedLogits.toList()))
                    .put("gray_fill_float_bits", JSONArray(fill.map { it.toRawBits() })))
                allPass = allPass && error <= 0.0001
                File(target.filesDir, "android_occlusion_report.json").writeText(
                    JSONObject().put("records", records).put("device", Build.MODEL)
                        .put("runtime", engine.runtimeVersion).put("max_signed_score_error", maxError).toString(2))
                // Record all cases before failing; preserve the original strict tolerance.
            }
            File(target.filesDir, "android_occlusion_report.json").writeText(
                JSONObject().put("passed", allPass).put("records", records).put("device", Build.MODEL)
                    .put("runtime", engine.runtimeVersion).put("max_signed_score_error", maxError)
                    .put("limitations", "Development attribution parity only; no clinical explanation or lesion segmentation.").toString(2))
        }
        assertTrue("Occlusion reference mismatch; inspect recorded masked input hashes/logits without weakening tolerance.", allPass)
    }
}
