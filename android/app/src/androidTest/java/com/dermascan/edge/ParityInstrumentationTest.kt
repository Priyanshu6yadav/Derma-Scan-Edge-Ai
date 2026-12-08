package com.dermascan.edge

import android.graphics.BitmapFactory
import android.os.Build
import android.os.Debug
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.dermascan.edge.domain.*
import com.dermascan.edge.data.ImageDecoder
import androidx.core.content.FileProvider
import com.dermascan.edge.inference.*
import com.dermascan.edge.preprocessing.*
import com.dermascan.edge.quality.FrozenQuality
import org.json.*
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.sqrt

/** Opt-in local fixtures: never distribute this test APK or its private assets. */
@RunWith(AndroidJUnit4::class)
class ParityInstrumentationTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val assets = instrumentation.context.assets
    private fun manifest() = JSONObject(assets.open("manifest.json").bufferedReader().use { it.readText() })
    private fun floats(name: String): FloatArray {
        val bytes = assets.open(name).use { it.readBytes() }
        require(bytes.size == 3 * 224 * 224 * 4)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }
    private fun rgb(record: JSONObject): RgbImage {
        val bytes = assets.open(record.getString("rgb_file")).use { it.readBytes() }
        val width = record.getInt("width"); val height = record.getInt("height")
        require(bytes.size == width * height * 3)
        val pixels = IntArray(width * height) { i ->
            ((bytes[i*3].toInt() and 255) shl 16) or ((bytes[i*3+1].toInt() and 255) shl 8) or (bytes[i*3+2].toInt() and 255)
        }
        return RgbImage(width,height,pixels)
    }
    private fun hash(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
    private fun write(name: String, report: JSONObject) { File(target.filesDir,name).writeText(report.toString(2)) }
    private fun outcomeName(outcome: Outcome) = when(outcome) { Outcome.FLAGGED -> "Flagged"; Outcome.NOT_FLAGGED -> "Not Flagged"; Outcome.UNRESOLVED -> "Unresolved" }
    private fun quality(json: JSONObject) = QualityMetrics(json.getDouble("Sharpness"),json.getDouble("Brightness"),json.getDouble("Dark Fraction"),json.getDouble("Bright Fraction"))
    @Test fun offlineManifestHasNoNetworkPermissions() {
        @Suppress("DEPRECATION")
        val info=target.packageManager.getPackageInfo(target.packageName,android.content.pm.PackageManager.GET_PERMISSIONS or android.content.pm.PackageManager.GET_PROVIDERS)
        val permissions=info.requestedPermissions?.toSet().orEmpty()
        assertFalse("INTERNET permission must be removed from merged manifest", "android.permission.INTERNET" in permissions)
        assertFalse("Network-state permission is unnecessary", "android.permission.ACCESS_NETWORK_STATE" in permissions)
        assertFalse("Automatic telemetry provider must be removed", info.providers?.any { it.name=="ai.onnxruntime.TelemetryInitializer" } ?: false)
    }
    @Test fun rawTensorInferenceAndRawRgbParity() {
        val manifest = manifest(); val records = manifest.getJSONArray("records")
        val details = JSONArray(); var maximumLogitError = 0.0; var maximumProbabilityError = 0.0
        OfflineEngine(target.assets).use { engine ->
            assertEquals(manifest.getString("model_sha256"),engine.config.sha256)
            for(i in 0 until records.length()) {
                val r = records.getJSONObject(i); val id = r.getString("id")
                val tensorBytes = assets.open(r.getString("input_file")).use { it.readBytes() }
                assertEquals("$id tensor checksum",r.getString("input_sha256"),hash(tensorBytes))
                val rgbBytes = assets.open(r.getString("rgb_file")).use { it.readBytes() }
                assertEquals("$id RGB checksum",r.getString("rgb_sha256"),hash(rgbBytes))
                val input = floats(r.getString("input_file")); val image = rgb(r)
                val computed = FrozenPreprocessing.tensor(image, engine.config)
                val tensorError = computed.indices.maxOf { abs(computed[it]-input[it]).toDouble() }
                assertEquals("$id preprocessing",0.0,tensorError,1e-6)
                val q = FrozenQuality.measure(image); val expectedQ = quality(r.getJSONObject("quality"))
                assertEquals("$id sharpness",expectedQ.sharpness,q.sharpness,0.001)
                assertEquals("$id brightness",expectedQ.brightness,q.brightness,0.0001)
                assertEquals("$id dark fraction",expectedQ.darkFraction,q.darkFraction,1e-12)
                assertEquals("$id bright fraction",expectedQ.brightFraction,q.brightFraction,1e-12)
                assertEquals("$id quality decision",r.getBoolean("quality_passed"),q.accepted(engine.config))
                val logits = engine.predict(input); val scores = Postprocessing.scores(logits,engine.config.malignantClassIds,engine.config.temperature)
                val expectedLogits = r.getJSONArray("logits"); val expectedProb = r.getJSONArray("probabilities")
                val logitError = logits.indices.maxOf { abs(logits[it]-expectedLogits.getDouble(it)) }
                val probabilityError = logits.indices.maxOf { abs(scores.probabilities[it]-expectedProb.getDouble(it)) }
                maximumLogitError = maxOf(maximumLogitError,logitError); maximumProbabilityError = maxOf(maximumProbabilityError,probabilityError)
                val outcome = Postprocessing.outcome(scores.malignancy,q.accepted(engine.config),engine.config.threshold)
                details.put(JSONObject().put("id",id).put("logit_max_abs",logitError).put("probability_max_abs",probabilityError).put("tensor_max_abs",tensorError).put("outcome",outcomeName(outcome)))
                // Preserve numerical evidence even if a later assertion fails.
                write("android_parity_report.json",JSONObject().put("records",details).put("runtime",engine.runtimeVersion).put("provider","CPUExecutionProvider").put("device",Build.MODEL).put("android",Build.VERSION.RELEASE))
                assertTrue("$id logit error=$logitError",logitError <= 0.001)
                assertTrue("$id probability error=$probabilityError",probabilityError <= 0.0001)
                assertEquals("$id top1",r.getString("predicted_class"),engine.config.classNames[scores.predictedIndex])
                assertEquals("$id malignancy",r.getDouble("malignancy_score"),scores.malignancy,0.0001)
                assertEquals("$id final decision",r.getString("outcome"),outcomeName(outcome))
            }
            val cases = manifest.getJSONArray("decision_cases")
            for(i in 0 until cases.length()) {
                val c=cases.getJSONObject(i)
                assertEquals(c.getString("id"),c.getString("outcome"),outcomeName(Postprocessing.outcome(c.getDouble("malignancy_score"),quality(c.getJSONObject("quality")).accepted(engine.config),engine.config.threshold)))
            }
            write("android_parity_report.json",JSONObject().put("passed",true).put("records",details).put("model_sha256",engine.config.sha256)
                .put("max_logit_error",maximumLogitError).put("max_probability_error",maximumProbabilityError)
                .put("runtime",engine.runtimeVersion).put("provider","CPUExecutionProvider").put("device",Build.MODEL).put("android",Build.VERSION.RELEASE))
        }
    }
    /** Production ContentResolver decode parity is separate from tensor parity. Optional private copies cover all development references. */
    @Test fun syntheticEncodedImageParity() {
        val records=manifest().getJSONArray("records");val report=JSONArray();var allPass=true
        write("android_decode_report.json",JSONObject().put("passed",false).put("status","in_progress").put("records",report))
        val encoded = mutableMapOf<String,JSONObject>()
        val metadata = try { assets.open("encoded_sources.json").bufferedReader().use { JSONObject(it.readText()) } } catch (_: java.io.FileNotFoundException) { null }
        metadata?.getJSONArray("records")?.let { entries -> for (i in 0 until entries.length()) { val e=entries.getJSONObject(i);encoded[e.getString("id")]=e } }
        OfflineEngine(target.assets).use { engine ->
            for(i in 0 until records.length()) {
                val r=records.getJSONObject(i)
                val id=r.getString("id")
                val source = if (encoded.containsKey(id)) encoded.getValue(id).getString("encoded_file") else {
                    if(r.getString("category")!="synthetic")continue
                    r.getString("source_image").substringAfterLast('/')
                }
                try {
                val encodedBytes=assets.open(source).use { it.readBytes() }
                encoded[id]?.let { assertEquals("$id encoded checksum",it.getString("sha256"),hash(encodedBytes)) }
                val directory=File(target.cacheDir,"captures").apply { mkdirs() }
                val file=File(directory,source)
                file.writeBytes(encodedBytes)
                val uri=FileProvider.getUriForFile(target,target.packageName+".files",file)
                val decoded=try { ImageDecoder.decode(target.contentResolver,uri) } finally { file.delete() }
                val image=decoded.rgb; val pixels=image.pixels; decoded.bitmap.recycle()
                val decodedTensor=FrozenPreprocessing.tensor(image,engine.config);val expected=floats(r.getString("input_file"))
                val error=expected.indices.maxOf { abs(expected[it]-decodedTensor[it]).toDouble() }
                val raw=rgb(r);val rgbMax=raw.pixels.indices.maxOf { index ->
                    val a=raw.pixels[index];val b=pixels[index]
                    maxOf(abs((a shr 16 and 255)-(b shr 16 and 255)),abs((a shr 8 and 255)-(b shr 8 and 255)),abs((a and 255)-(b and 255)))
                }
                val logits=engine.predict(decodedTensor);val scores=Postprocessing.scores(logits,engine.config.malignantClassIds,engine.config.temperature)
                val q=FrozenQuality.measure(image);val outcome=Postprocessing.outcome(scores.malignancy,q.accepted(engine.config),engine.config.threshold)
                val logitError=logits.indices.maxOf { abs(logits[it]-r.getJSONArray("logits").getDouble(it)) }
                val probabilityError=logits.indices.maxOf { abs(scores.probabilities[it]-r.getJSONArray("probabilities").getDouble(it)) }
                val pass=error<=1e-6 && logitError<=0.001 && probabilityError<=0.0001 && engine.config.classNames[scores.predictedIndex]==r.getString("predicted_class") && outcomeName(outcome)==r.getString("outcome")
                allPass=allPass&&pass
                report.put(JSONObject().put("id",r.getString("id")).put("rgb_max_abs",rgbMax).put("tensor_max_abs",error).put("logit_max_abs",logitError).put("probability_max_abs",probabilityError).put("passed",pass))
                } catch (failure: Exception) {
                    allPass=false
                    report.put(JSONObject().put("id",id).put("passed",false).put("error",failure.message))
                }
                write("android_decode_report.json",JSONObject().put("passed",false).put("status","in_progress").put("records",report))
            }
        }
        write("android_decode_report.json",JSONObject().put("passed",allPass).put("records",report).put("exif_policy","ignore to preserve frozen Python"))
        assertTrue("Encoded-image parity failed. Inspect android_decode_report.json; do not mark camera verified.",allPass)
    }
    @Test fun benchmarkCpu() {
        val first=manifest().getJSONArray("records").getJSONObject(0)
        val input=floats(first.getString("input_file"));val image=rgb(first)
        val report=JSONArray()
        for(threads in listOf(1,2)) {
            val initStart=SystemClock.elapsedRealtimeNanos()
            OfflineEngine(target.assets,threads).use { engine ->
                val initMs=(SystemClock.elapsedRealtimeNanos()-initStart)/1e6
                val coldStart=SystemClock.elapsedRealtimeNanos();engine.predict(input);val coldMs=(SystemClock.elapsedRealtimeNanos()-coldStart)/1e6
                repeat(5) { engine.predict(input) }
                val latencies=mutableListOf<Double>();val pre=mutableListOf<Double>();val quality=mutableListOf<Double>();val post=mutableListOf<Double>();val total=mutableListOf<Double>()
                repeat(30) {
                    val t=SystemClock.elapsedRealtimeNanos();FrozenPreprocessing.tensor(image,engine.config);val a=SystemClock.elapsedRealtimeNanos()
                    FrozenQuality.measure(image);val b=SystemClock.elapsedRealtimeNanos();val logits=engine.predict(input);val c=SystemClock.elapsedRealtimeNanos()
                    Postprocessing.scores(logits,engine.config.malignantClassIds);val d=SystemClock.elapsedRealtimeNanos()
                    pre.add((a-t)/1e6);quality.add((b-a)/1e6);latencies.add((c-b)/1e6);post.add((d-c)/1e6);total.add((d-t)/1e6)
                }
                report.put(JSONObject().put("threads",threads).put("model_init_ms",initMs).put("cold_inference_ms",coldMs).put("warmup",5).put("repetitions",30)
                    .put("raw_inference_ms",JSONArray(latencies)).put("raw_preprocessing_ms",JSONArray(pre)).put("raw_quality_ms",JSONArray(quality)).put("raw_postprocessing_ms",JSONArray(post)).put("raw_rgb_to_result_ms",JSONArray(total))
                    .put("inference_ms",stats(latencies)).put("preprocessing_ms",stats(pre)).put("quality_ms",stats(quality)).put("postprocessing_ms",stats(post)).put("rgb_to_result_ms",stats(total))
                    .put("runtime",engine.runtimeVersion).put("native_heap_allocated_bytes",Debug.getNativeHeapAllocatedSize()).put("pss_kb",Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }.totalPss))
            }
        }
        write("android_benchmark.json",JSONObject().put("device",Build.MODEL).put("manufacturer",Build.MANUFACTURER).put("android",Build.VERSION.RELEASE).put("abi",Build.SUPPORTED_ABIS.joinToString())
            .put("provider","CPUExecutionProvider").put("configurations",report).put("pending","camera decode latency, startup, peak and sustained memory, battery and thermal profiling; no hardware acceleration tested"))
    }
    private fun stats(values:List<Double>):JSONObject {
        val sorted=values.sorted();val mean=values.average();val median=(sorted[sorted.size/2-1]+sorted[sorted.size/2])/2
        return JSONObject().put("mean",mean).put("median",median).put("std",sqrt(values.sumOf{(it-mean)*(it-mean)}/values.size)).put("p95",sorted[ceil(.95*sorted.size).toInt()-1]).put("min",sorted.first()).put("max",sorted.last())
    }
}
