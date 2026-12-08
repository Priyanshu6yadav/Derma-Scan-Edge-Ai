package com.dermascan.edge.camera

import android.net.Uri
import android.util.Size
import android.view.MotionEvent
import androidx.activity.compose.BackHandler
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.LocalLifecycleOwner
import java.io.File

@Composable fun CameraScreen(onCapture: (Uri) -> Unit, onBack: () -> Unit) {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current
    val previewView = remember { PreviewView(context) }
    val capture = remember {
        val resolutionSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(2048, 1536),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
                )
            )
            .build()
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setResolutionSelector(resolutionSelector)
            .build()
    }
    var boundCamera by remember { mutableStateOf<Camera?>(null) }
    var provider by remember { mutableStateOf<ProcessCameraProvider?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var capturing by remember { mutableStateOf(false) }
    var active by remember { mutableStateOf(true) }
    BackHandler(onBack = { if (!capturing) onBack() })
    DisposableEffect(lifecycle) {
        active = true
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (active) try {
                provider = future.get()
                val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
                boundCamera = provider?.bindToLifecycle(lifecycle, CameraSelector.DEFAULT_BACK_CAMERA, preview, capture)
            } catch (failure: Exception) { error = failure.message ?: "Unable to open camera" }
        }, ContextCompat.getMainExecutor(context))
        onDispose { active = false; provider?.unbindAll() }
    }
    Column(Modifier.fillMaxSize().safeDrawingPadding(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Research image capture", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.padding(horizontal = 20.dp))
        Box(Modifier.weight(1f).fillMaxWidth()) {
            AndroidView(factory = {
                previewView.apply { setOnTouchListener { view, event ->
                    if(event.action == MotionEvent.ACTION_UP) {
                        view.performClick()
                        val point = meteringPointFactory.createPoint(event.x,event.y)
                        boundCamera?.cameraControl?.startFocusAndMetering(FocusMeteringAction.Builder(point).build())
                        true
                    } else true
                } }
            }, modifier = Modifier.fillMaxSize())
            Box(Modifier.align(Alignment.Center).size(220.dp).border(2.dp, MaterialTheme.colorScheme.primary))
        }
        Text("Framing guide only — not a lesion detector. Use even lighting, tap to focus and retake blurred captures. EXIF/camera parity is pending.", modifier = Modifier.padding(horizontal = 20.dp))
        error?.let { Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(horizontal = 20.dp)) }
        Row(Modifier.fillMaxWidth().padding(20.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            OutlinedButton(onClick = onBack, enabled = !capturing) { Text("Back") }
            Button(enabled = provider != null && !capturing, onClick = {
                capturing = true
                try {
                val directory = File(context.cacheDir, "captures").apply { check(isDirectory || mkdirs()) { "Cannot create temporary capture directory" } }
                val file = File.createTempFile("research-", ".jpg", directory)
                capture.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), ContextCompat.getMainExecutor(context),
                    object : ImageCapture.OnImageSavedCallback {
                        override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                            if (!active) { file.delete(); return }
                            capturing = false
                            onCapture(FileProvider.getUriForFile(context, context.packageName + ".files", file))
                        }
                        override fun onError(failure: ImageCaptureException) { file.delete(); if(active) { capturing = false; error = failure.message } }
                    })
                } catch (failure: Exception) { capturing = false; error = failure.message ?: "Capture failed" }
            }) { Text(if(capturing) "Capturing…" else "Capture") }
        }
    }
}
