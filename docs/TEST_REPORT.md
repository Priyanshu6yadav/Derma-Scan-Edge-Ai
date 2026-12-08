# Test report

## Executed Python reference tests

On 2026-12-08, `.venv/bin/python -m unittest discover -s tests -v` passed eleven tests. Full output: `reports/phase31_python_tests.txt`.

Coverage: frozen checksums and ONNX integrity/I/O; original notebook tensor and quality equivalence; raw tensor byte order/size/checksums; repeated inference logits/probabilities/top-1/outcomes; preservation of old 12 fixtures; two-per-class validation membership; intentional no-EXIF behavior; threshold inclusivity; invalid/nonfinite input handling; stable softmax at large logit magnitudes.

All 27 image fixtures were re-evaluated, without training or held-out threshold tuning. Six isolated decision cases test exactly-at and adjacent-to threshold boundaries. Unsupported non-skin cases are not evidence of working OOD detection.

## Required Android evidence

Build, JUnit, instrumentation, parity and performance results must be taken from actual tool output. No claims are made merely from source inspection. Required cases include missing/tampered assets, bad tensors, corrupted/large images, session repeated inference/cleanup, EXIF rotation, camera/gallery, permission denial, cancellation/lifecycle, no-internet manifest, airplane mode and physical-device memory/thermal checks.

Device tests and benchmarks remain pending until their corresponding reports identify the execution target and measurements. Python tests do not establish Android compilation, native runtime support or camera correctness.

## Executed pure JVM preprocessing tests

`reports/jvm_preprocessing_parity.json` records 27/27 raw-RGB fixture matches: maximum tensor and all quality absolute errors 0.0. This ran Kotlin2.2.21/OpenJDK17 with a config-shape compilation stub and the production primitive preprocessing overload; it does not test JSON parsing, Android decoding or native Android ONNX inference. Four Pillow golden/resampling tests and three experimental occlusion tests also passed via direct Kotlin/JUnit execution. Their Gradle/device execution remains a separate requirement.

The Python suite additionally verifies experimental occlusion against a known localized predictor. Private development attribution checks show high-attribution deletion exceeds equal-area random deletion on 10/12 examples and low-attribution deletion on12/12. This is not clinical validation.

## Actual Android build and device results

The final corrected arm64 debug APK (`54,102,755` bytes, SHA-256 `047b7db6e1423b6b93a44df13f92ac939643e84650e04090094828a4e26c9563`) and private instrumentation APK compiled offline using JDK 17 and Gradle 8.13. Gradle unit tests: **13 passed, 0 failed** (`PostprocessingTest` 3, `FrozenImageBytesTest` 3, `OcclusionAttributionTest` 3, `FrozenPreprocessingTest` 4). Final build logs: `reports/android_build_final_camera.log` and `reports/android_build_verified_final.log`; unit XML under `android/app/build/test-results/testDebugUnitTest`.

Physical Redmi Note 15 SE 5G core instrumentation: **6 passed, 0 failed** (`reports/android_verified_core_tests.log`, 13.343 s: `ParityInstrumentationTest` 4, `ImageDecoderInstrumentationTest` 2). Covers raw tensor/RGB 27, six boundary decisions, encoded ContentResolver-to-result 27, frozen/config hashes, merged-network-permission/telemetry removal, corrupt-image rejection, and transparent-image rejection. Raw parity also passed in airplane mode; the prior setting was restored.

Live physical-device UI verification on the final installed APK confirmed:
- CameraX capture with bounded `ResolutionSelector` (target 2048×1536, 4:3, avoiding >11.2 MP heap-budget failures on the 256 MB Dalvik heap), local quality pass (`Sharpness 319.969`), local ONNX CPU inference (`86.073 ms`), and end-to-end image-to-result latency (`634.436 ms`) on a neutral object.
- Automatic deletion of temporary capture files under `cache/captures` after decoding.
- Background/foreground transition (`KEYCODE_HOME` and resume) preserving the active result state, retake reset returning to Home, Model Information screen rendering, and system Back navigation returning to Home.
- Empty `AndroidRuntime:E` crash log across the test session.

Gallery picker (`PickVisualMedia`) invokes the Android system photo picker and remains manually verified rather than UI-automated; end-to-end camera EXIF-to-Python numerical parity also remains an engineering limitation documented in `CameraScreen.kt`.

The separately retained attribution instrumentation test **fails** strict numerical parity on 5/12 maps. This failure is investigated and documented, not hidden by the passing core subset. Initial and diagnostic failed logs/reports remain in `reports/`. Attribution UI stays disabled.

The app was installed and launched on the physical phone; private instrumentation package `com.dermascan.edge.test` was uninstalled after testing, leaving only `com.dermascan.edge`. See mobile benchmark and parity reports for measured scope and limitations.
