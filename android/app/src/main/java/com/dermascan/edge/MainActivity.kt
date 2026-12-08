package com.dermascan.edge

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.dermascan.edge.camera.CameraScreen
import com.dermascan.edge.domain.*
import com.dermascan.edge.ui.ResearchViewModel
import java.util.Locale

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Images are transient. Remove stale capture files left by a terminated process.
        if (savedInstanceState == null) cacheDir.resolve("captures").listFiles()?.filter { System.currentTimeMillis() - it.lastModified() > 3_600_000 }?.forEach { it.delete() }
        setContent {
            MaterialTheme(colorScheme = lightColorScheme(primary = Color(0xff17675b), secondary = Color(0xff4e625c),
                surface = Color(0xfff8faf7), background = Color(0xfff8faf7))) {
                val vm: ResearchViewModel = viewModel()
                val state by vm.state.collectAsStateWithLifecycle()
                var screen by rememberSaveable { mutableStateOf("home") }
                var permissionError by rememberSaveable { mutableStateOf<String?>(null) }
                BackHandler(enabled = screen == "info" || (screen == "result" && !state.loading)) {
                    if (screen == "result") vm.reset()
                    screen = "home"
                }
                val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
                    if (uri != null) { vm.analyse(uri); screen = "result" }
                }
                val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
                    if (granted) screen = "camera" else permissionError = "Camera permission was denied. You can select an image instead."
                }
                Surface(Modifier.fillMaxSize()) {
                    if (screen == "camera") {
                        CameraScreen(onCapture = { vm.analyse(it); screen = "result" }, onBack = { screen = "home" })
                    } else {
                        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 24.dp).verticalScroll(rememberScrollState()),
                            verticalArrangement = Arrangement.spacedBy(18.dp)) {
                            Spacer(Modifier.height(12.dp))
                            Text("DERMASCAN", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                            Text(if (screen == "info") "Model & limitations" else "Edge AI", style = MaterialTheme.typography.headlineLarge, fontWeight = FontWeight.Bold)
                            AssistChip(onClick = {}, label = { Text("Research prototype · Offline") })
                            if (screen == "home") {
                                Text("A local research assessment", style = MaterialTheme.typography.headlineSmall)
                                Text("Explore an experimental skin-lesion model on this phone. Images are processed locally; no account or internet connection is required.")
                                Notice("Not a diagnosis", "This prototype can miss skin cancer. Do not use a result to delay professional assessment.")
                                Text(state.status, color = MaterialTheme.colorScheme.primary)
                                if (state.loading) LinearProgressIndicator(Modifier.fillMaxWidth())
                                state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                                Button(onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                                    enabled = state.ready && !state.loading, modifier = Modifier.fillMaxWidth()) { Text("Select research image") }
                                OutlinedButton(onClick = {
                                    if (ContextCompat.checkSelfPermission(this@MainActivity, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) screen = "camera"
                                    else permission.launch(Manifest.permission.CAMERA)
                                }, enabled = state.ready && !state.loading, modifier = Modifier.fillMaxWidth()) { Text("Capture research image") }
                                permissionError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                                Text("Camera and gallery image parity is an engineering validation task. Raw tensor parity alone does not verify image decoding or camera orientation.", style = MaterialTheme.typography.bodySmall)
                                TextButton(onClick = { screen = "info" }) { Text("About the model & known failures") }
                            } else if (screen == "info") {
                                ModelInformation(state.config)
                                OutlinedButton(onClick = { screen = "home" }) { Text("Back to home") }
                            } else {
                                if (state.loading) { CircularProgressIndicator(); Text("Processing on this phone…") }
                                state.error?.let { Notice("Unresolved", it) }
                                state.preview?.let { Image(it.asImageBitmap(), "Selected research image", Modifier.fillMaxWidth().heightIn(max = 280.dp)) }
                                state.result?.let { result -> ResultContent(result, checkNotNull(state.config)) }
                                if (!state.loading) {
                                    Button(onClick = { vm.reset(); screen = "home" }, modifier = Modifier.fillMaxWidth()) { Text("Retake or select another image") }
                                    TextButton(onClick = { screen = "info" }) { Text("View model limitations") }
                                }
                            }
                            Spacer(Modifier.height(24.dp))
                        }
                    }
                }
            }
        }
    }
}
@Composable private fun Notice(title: String, body: String) {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer), shape = RoundedCornerShape(18.dp)) {
        Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Text(body, style = MaterialTheme.typography.bodyMedium)
        }
    }
}
private fun number(value: Double) = String.format(Locale.US, "%.3f", value)
@Composable private fun ResultContent(result: ResearchResult, config: DeploymentConfig) {
    val text = when(result.outcome) {
        Outcome.FLAGGED -> "Flagged" to "The experimental model flagged this image. Arrange professional assessment. This does not establish that cancer is present."
        Outcome.NOT_FLAGGED -> "Not flagged" to "Skin cancer cannot be ruled out. Do not use this result to delay medical assessment, especially for a changing, bleeding, painful or concerning lesion."
        Outcome.UNRESOLVED -> "Unresolved" to "The image failed the frozen quality checks. Retake it with clearer focus and even lighting, or seek professional assessment."
    }
    Notice(text.first, text.second)
    Text("Image quality", style = MaterialTheme.typography.titleLarge)
    val reasons = result.quality.reasons(config)
    Text(if (reasons.isEmpty()) "Passed frozen quality checks" else reasons.joinToString("\n"))
    Text("Sharpness ${number(result.quality.sharpness)} · Dark fraction ${number(result.quality.darkFraction)} · Bright fraction ${number(result.quality.brightFraction)}")
    Text("Passing image quality does not confirm that this is a supported skin lesion.", style = MaterialTheme.typography.bodySmall)
    Text("Experimental model scores", style = MaterialTheme.typography.titleLarge)
    val descriptions = listOf("Actinic keratosis", "Basal cell carcinoma", "Melanoma", "Nevus", "Squamous cell carcinoma", "Seborrheic keratosis")
    Text("Predicted category: ${config.classNames[result.scores.predictedIndex]} — ${descriptions[result.scores.predictedIndex]}")
    config.classNames.forEachIndexed { index, name ->
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) { Text(name); Text(number(result.scores.probabilities[index])) }
        LinearProgressIndicator(progress = { result.scores.probabilities[index].toFloat() }, modifier = Modifier.fillMaxWidth())
    }
    Text("Grouped malignancy score: ${number(result.scores.malignancy)}")
    Text("Maximum model score: ${number(result.scores.confidence)} · Normalized entropy: ${number(result.scores.entropy)}")
    Text("These scores describe model output. They are not clinically validated probabilities of your condition.", style = MaterialTheme.typography.bodySmall)
    Text("Local model inference: ${number(result.timings.inferenceMs)} ms\nImage-to-result: ${number(result.timings.totalMs)} ms\nVersion: ${result.version}")
    Notice("Attribution unavailable", "Mobile attribution has not passed faithfulness and latency checks. No heatmap is generated. Attribution would describe model influence, not clinical evidence or lesion segmentation.")
}
@Composable private fun ModelInformation(config: DeploymentConfig?) {
    Text("MobileNetV3-Small · 1,524,006 parameters\nMixed ONNX artifact · approximately 4.321 MB\nMedical initialization: MILK10k clinical; target: PAD-UFES-20. HAM10000 was used in research comparisons.")
    Notice("Serious held-out limitations", "Five of seven melanoma images were missed. SCC subtype recall was zero. The system did not meet the 90% malignant flagging target. Unsupported-image detection is unvalidated.")
    Text("Held-out evaluation: 325 images / 196 patients\nAccuracy 0.6800 · Macro F1 0.5126\nAUROC 0.8911 · Quality coverage 0.9477\nRaw sensitivity 0.8684 · Raw specificity 0.7514\nComplete-system malignant flag rate 0.8421")
    Text("No clinical validation has been completed. Performance on Indian populations and arbitrary consumer smartphone images is not established. Quality rejection may introduce bias.")
    Text("Privacy", style = MaterialTheme.typography.titleLarge)
    Text("No internet permission, analytics, remote inference or image history. Selected images are read locally. Captures use temporary app cache, removed after decoding. Interrupted captures older than one hour are removed on launch. Android photo-picker and camera permissions remain under your control.")
    Text("Frozen preprocessing intentionally does not apply EXIF orientation. Decode/resize parity must be checked on target hardware. Wide-gamut, transparent and images over 24 megapixels are rejected explicitly.")
    Text("Version ${config?.version ?: "unavailable"}\nSHA-256\n${config?.sha256 ?: "unavailable"}", style = MaterialTheme.typography.bodySmall)
}
