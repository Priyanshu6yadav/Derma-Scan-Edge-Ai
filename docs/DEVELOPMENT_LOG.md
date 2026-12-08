# Development log

## 2026-12-08 — frozen-model continuation audit

The development request starts from completed research phases rather than authorizing retraining. Read existing notebook definitions and saved metrics, checked ONNX graphs with `onnx.checker.check_model`, initialized ONNX Runtime CPU sessions, and verified deployment SHA-256 against the frozen configuration. Inspected final checkpoint metadata without changing weights. Verified training/validation/held-out image paths and patient IDs are disjoint.

Confirmed 12 existing validation parity fixture records and exact Python preprocessing implementation. Identified the no-EXIF inference/training-EXIF discrepancy, quality-scale details, stale held-out-completion manifest flag, unfinished manual duplicate decisions, absent Git history, and empty notebook06. Preserved existing research artifacts.

Created `PROJECT_AUDIT.md`, `RESEARCH_FINDINGS.md`, `EXPERIMENT_REGISTRY.md`, `MODEL_CARD.md`, `PRIVACY_AND_LIMITATIONS.md`, and `CAPSTONE_REPORT.md`. Research tables derive directly from existing CSV/JSON artifacts, not fresh held-out inference. Academic titles/authors/venues were checked against publisher/proceedings/arXiv records. No university template was found, so the capstone is structured technical documentation rather than an invented university submission.

Verified runtime at initial audit: NumPy 2.5.5, Pillow 13.0.0, PyTorch 2.15.0, torchvision 0.29.2, ONNX Runtime 1.32.0. Local tool sandbox GPU visibility may differ from normal execution; this continuation needs no training. CPU is intentionally the Android inference parity reference provider, independently of Apple MPS training preferences.

### Initial phase status

| Phase | Evidence-backed status at audit |
| --- | --- |
| 1–30 research | Existing checkpoints/results retained; independent reproduction of every experiment not attempted |
| 31.1 | Existing 12 real validation fixtures; extended reference implementation and tests in progress |
| 31.2–31.4 | Android environment inspection, implementation and parity work in progress; consult engineering reports |
| 31.5 | Research Grad-CAM/occlusion evidence exists; no verified mobile attribution at initial audit |
| 31.6 | Research UI implementation pending verification |
| 32 | No measured physical Redmi results at initial audit; build/emulator feasibility under inspection |
| 33 | Evidence-grounded documentation created; engineering completion recorded by associated reports |

Later verification results should be appended with exact commands and observed outcomes. A physical-device blocker must not be marked complete by an emulator or host benchmark.

## 2026-12-08 — implemented engineering continuation

Completed a standalone frozen Python reference and27 image/six decision fixtures in a new private bundle, preserving old12 fixtures and all frozen assets. Eleven Python tests pass. Deterministic Kotlin raw-RGB preprocessing and quality match all 27 exactly in host JVM tests.

Implemented Kotlin/Compose/CameraX/ViewModel/StateFlow offline app with checksum-pinned model/config, CPU ONNX Runtime 1.32.0, session/resource cleanup, quality-first outcomes, privacy controls and explicit held-out limitations. Built and installed corrected arm64 APK on the actual REDMI Note 15 SE 5G, Android 16. Thirteen Gradle unit tests and five core phone instrumentation tests pass. Actual decoding of all 27 source images, inference, quality and decisions match. Removed ONNX dependency-injected network permissions and telemetry initializer explicitly after examining the merged manifest. PNG profile handling was corrected to preserve Pillow raw RGB semantics, not change normalization.

Measured CPU 1/2 threads with five warmups and30 repeats. CPU 2 mean inference15.262ms and RGB-to-result92.842ms, excluding decode/UI. Airplane-mode raw parity passed and original setting was restored. APK packaging-only ABI restriction reduced99.2MB universal debug build to54.0MB arm64. Private fixture test package was removed after tests.

Added experimental constant-gray occlusion with host development faithfulness checks. Native attribution failed strict parity on5/12 maps despite identical mask tensor hashes, with approximately one output-quantization-step logit differences. Kept the feature disabled and preserved failures/diagnostics. This is a real remaining engineering limitation; basic fixture parity does not establish arbitrary-input numerical equivalence. No training, model modification, threshold tuning, re-export or held-out metric overwrite occurred.

Physical camera/gallery/lifecycle observations and remaining benchmark gaps are recorded separately as they are executed. Battery/thermal and extended memory testing are not marked complete.

## 2026-12-08 — camera capture resolution, lifecycle & final device verification

Initial physical CameraX capture on the Redmi Note 15 SE 5G triggered `ImageDecoder`'s device memory budget limit (~11.2 MP on a 256 MB `dalvik.vm.heapgrowthlimit`). Added a CameraX `ResolutionSelector` (4:3, target `2048×1536`, closest lower then higher) in `CameraScreen.kt`, updated `ImageDecoder.kt` to report the computed megapixel budget accurately, and added `rememberSaveable` + `BackHandler` navigation handling in `MainActivity.kt`.

Verified offline with JDK 17 and Gradle 8.13: 11/11 Python tests, 13/13 Gradle unit tests, and 6/6 core physical-device instrumentation tests (`ParityInstrumentationTest` + `ImageDecoderInstrumentationTest`) passed. Live physical-phone UI tests confirmed CameraX capture -> quality pass -> local inference (`86.073 ms` inference, `634.436 ms` image-to-result), automatic `cache/captures` cleanup, background/foreground state preservation, retake reset, Model Information display, and Back navigation with empty `AndroidRuntime:E` logs. Uninstalled `com.dermascan.edge.test` afterward and verified all frozen model/config SHA-256 hashes remained unchanged.
