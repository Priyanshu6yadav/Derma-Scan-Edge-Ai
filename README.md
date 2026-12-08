# DermaScan Edge AI

Offline skin-lesion classification **research prototype** using a frozen, mixed-precision MobileNetV3-Small model. This is an existing capstone project; the research notebooks/results are retained. No clinical validation has been completed. Five of seven held-out melanoma images were missed, SCC subtype recall was zero, and unsupported-image detection is not validated.

## Continue after a restart

Android engineering does not require executing old notebook training cells. Use the project virtual environment for the reference tools:

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/stage_android_assets.py
```

The frozen model and config live in `models/final_deployment/exports`. The selected model checksum is `6b1e6b5b1bf0fa65f1afbb458393941f00152bdfa55cdf212eece2608f508e50`. Tools verify it before use. Never retrain, replace, re-export, or tune it using held-out data.

## Reference fixtures

The extended local fixture bundle already exists in `models/final_deployment/exports/android_parity_v2`. To generate a **new** reproducible bundle, use an unused destination:

```sh
.venv/bin/python scripts/generate_parity_fixtures.py --output models/final_deployment/exports/android_parity_new
```

Generation refuses to overwrite existing evidence. It samples only final development validation (seed42), with two examples per class and synthetic edge cases. Raw RGB, Float32 NCHW tensors, expected scores/quality/decisions and SHA-256 checksums remain local. The original Phase31.1 fixtures are preserved. Do not commit or publish patient images, metadata or tensors without license/privacy review.

The pure JVM check isolates Kotlin resize/normalization/quality from Android decoding:

```sh
JAVA_HOME=/path/to/jdk17 .venv/bin/python scripts/check_jvm_preprocessing.py
```

It requires cached Kotlin compiler artifacts (see script help), uses a compile-only configuration shape stub, and does not prove Android inference. Actual evidence is in `reports/` and the engineering documents below.

## Android

Native Kotlin/Compose/CameraX/ONNX Runtime source is in `android/`. See `android/README.md` for supported local build commands and device tests when generated. `android_app/` is the original empty directory and has not been repurposed. The app does not need internet permission or a remote backend. The camera/gallery pathway is a research feature whose image decoding and numerical parity must be verified on the actual device.

Only the verified model/config are staged in ordinary app assets. Private fixtures are opt-in instrumentation-test assets; never distribute the fixture-containing test APK. No signing credentials are included.

## Evidence and documentation

- [Project audit](docs/PROJECT_AUDIT.md), [development log](docs/DEVELOPMENT_LOG.md), [experiment registry](docs/EXPERIMENT_REGISTRY.md)
- [Frozen preprocessing specification](docs/PREPROCESSING_SPECIFICATION.md), [inference parity](docs/INFERENCE_PARITY_REPORT.md), [test report](docs/TEST_REPORT.md)
- [Android architecture](docs/ANDROID_ARCHITECTURE.md), [mobile benchmarks](docs/MOBILE_BENCHMARK.md), [experimental attribution](docs/EXPLAINABILITY_ENGINEERING.md)
- [Model card](docs/MODEL_CARD.md), [privacy and limitations](docs/PRIVACY_AND_LIMITATIONS.md)
- [Research findings](docs/RESEARCH_FINDINGS.md), [capstone technical report](docs/CAPSTONE_REPORT.md)

The held-out evaluation is already complete in `results/heldout_evaluation_summary.json`; the frozen manifest contains an older `held_out_test_completed:false` field. This discrepancy is documented without modifying the frozen file. Manual near-duplicate adjudication and external/clinical validation remain limitations, not completed work.
