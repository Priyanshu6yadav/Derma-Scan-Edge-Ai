# Android architecture and operational boundaries

The new native project is in `android/`; the pre-existing empty `android_app/` directory is preserved. No Python notebook or frozen model was reorganized. This is a local research application, not a clinical product.

## Layers

- `MainActivity.kt`: Compose/Material 3 home, gallery picker, camera route, image-quality/results and model-information content. Three explicit outcomes, non-exclusionary not-flagged language, visible melanoma/SCC limitations. No history storage or cloud service.
- `camera/CameraScreen.kt`: CameraX preview/capture, runtime camera permission, temporary capture file, focus and framing guidance. Framing does not locate or segment a lesion.
- `ui/ResearchViewModel.kt`: lifecycle-held engine and immutable StateFlow UI state, coroutines for off-main-thread decode/preprocessing/quality/inference, serialized native calls and cleanup.
- `data/ImageDecoder.kt`: bounds check and explicit size/format rejection; BitmapFactory decoded pixels, no automatic EXIF transpose, sRGB/opaque input restrictions until wider decoding is verified.
- `domain/DeploymentConfig.kt`: parse frozen JSON parameters; strict class/order/input/asset contract. `ResearchResult.kt` holds scores, quality, outcome and stage timings.
- `inference/OfflineEngine.kt`: verify local asset checksum, one reusable ONNX Runtime CPU session, 2 intra-op / 1 inter-op thread by default; input tensors and result native handles closed for every call, session closed on teardown. No inference server or Mac connection.
- `inference/Postprocessing.kt`: stable softmax, grouped malignancy score, confidence, normalized entropy and quality-first decision. Configuration is read from JSON rather than copying tunable thresholds into UI code.
- `preprocessing/FrozenPreprocessing.kt`: deterministic Pillow-compatible RGB resizing, antialiasing, letterbox and Float32 CHW normalization. JVM fixture tests isolate this from Android decoding.
- `quality/FrozenQuality.kt`: no-padding quality resize, exact grayscale conversion, valid Laplacian and gate measurements.
- `explanation/`: experimental attribution implementation, separately tested and not represented as verified mobile Grad-CAM or lesion segmentation.

## Assets and data

Run `.venv/bin/python scripts/stage_android_assets.py` from the project root to copy the hash-verified model and frozen JSON into main assets. The script refuses to replace differing existing assets. No patient image or tensor belongs in the ordinary app assets.

Private parity fixtures remain under the ignored `models/final_deployment/exports/android_parity_v2` directory. Instrumentation builds may explicitly stage local test assets; never publish that test APK or commit fixtures without license/privacy review. App camera files are temporary; no image history is retained. The Android manifest requests camera access, does not request INTERNET, disables backup and cleartext traffic.

## Dependency provenance

Pinned versions are engineering choices, not claims of latest releases. Official sources verified during development:

- [Android Gradle Plugin 8.13 compatibility](https://developer.android.com/build/releases/agp-8-13-0-release-notes): Gradle 8.13 / JDK 17; 8.13.2 patch.
- [Kotlin release history](https://kotlinlang.org/docs/releases.html) and [Kotlin Android plugin 2.2.21](https://plugins.gradle.org/plugin/org.jetbrains.kotlin.android/2.2.21).
- [Compose BOM](https://developer.android.com/develop/ui/compose/bom) and [Google Maven repository](https://maven.google.com/web/index.html#androidx.compose:compose-bom).
- [Activity release notes](https://developer.android.com/jetpack/androidx/releases/activity), [Lifecycle release notes](https://developer.android.com/jetpack/androidx/releases/lifecycle), [CameraX release notes](https://developer.android.com/jetpack/androidx/releases/camera).
- [ONNX Runtime Android installation](https://onnxruntime.ai/docs/install/) and [official 1.32.0 Android POM](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.32.0/onnxruntime-android-1.32.0.pom), matching Python's version.

Local SDK inventory initially contains API37 and build-tools36, while pinned AGP8.13 officially supports API36.1. Any API37 suppression/build workaround must be documented in Android build notes and is not evidence of a fully supported toolchain. Do not silently download or change system SDKs. Build and device evidence take precedence over this source architecture description.

## Release gates

JVM raw-RGB equality does not establish Android bitmap decode parity or ONNX execution parity. Physical phone camera/lifecycle/offline functionality, native memory, thermal behavior and repeated-inference benchmarks must be measured on the named device. The interface labels camera/gallery parity and mobile attribution limitations. No clinically reassuring claim is permitted on quality failure or low model score.
