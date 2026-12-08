# Inference parity report

## Verified Python baseline (2026-12-08)

- Frozen mixed model SHA-256: `6b1e6b5b1bf0fa65f1afbb458393941f00152bdfa55cdf212eece2608f508e50` (4,321,063 bytes).
- Frozen configuration SHA-256: `9fefed5228159e1c9a5469a1f21604d90ef97da65907ae41d67aa4498917d9a1`.
- FP32 ONNX checksum: `673143f6f53f2204fb34240764645fcf6854399bead6041252060ea9e42f2f76`.
- Final PyTorch checkpoint checksum: `9ab90b6a1bd87fc44bedd6e2207fc56fb1fb1635743cb5f3253c9a4d8f210239`. Fine-tuning epoch 3, 1,524,006-parameter classifier.
- Both ONNX graphs pass `onnx.checker.check_model`. Input `image`, Float32 `[1,3,224,224]`; output `logits`, Float32 `[1,6]`.
- Python ONNX Runtime 1.32.0, CPUExecutionProvider, intra-op 2 / inter-op 1, graph optimization all.
- Original 12 fixture input checksums preserved exactly; repeated logits meet 0.001 tolerance. New reference tensors/quality match the original notebook implementation exactly.
- New private manifest: `models/final_deployment/exports/android_parity_v2/manifest.json`: 27 image records plus six isolated boundary decisions, all checksummed. Twelve patient-derived images come only from final development validation. No held-out fixture selection or threshold fitting.
- Automated suite: `reports/phase31_python_tests.txt`, eleven tests passed. Reproduce with `.venv/bin/python -m unittest discover -s tests -v`.

## Android acceptance status

Android numerical, decoding, preprocessing, quality and final-decision parity require execution of the instrumentation tests on the built app and a connected emulator/device. Source implementation is not proof of successful parity. Runtime/provider-specific errors and build/test evidence are recorded separately when available. Physical Redmi Note 15 SE results must be measured on that phone.

The camera path must remain explicitly experimental until image-to-result parity passes. Python omits EXIF transpose; camera/gallery decoding must not silently rotate the frozen reference. Raw-RGB preprocessing tests isolate resize/quality behavior from decoder differences. JPEG decode differences need separate analysis.

## Preservation

Frozen model, frozen JSON, original fixtures, notebooks and existing research result files were not overwritten by this work. The stale frozen `held_out_test_completed:false` field is documented, not edited. Actual held-out completion is evidenced by `results/heldout_evaluation_summary.json`.

## Pure Kotlin/JVM pixel processing evidence

`reports/jvm_preprocessing_parity.json`: all 27 raw-RGB fixtures match exactly, max tensor error0.0 and max sharpness/brightness/fraction errors0.0. Reproduce with `JAVA_HOME=<JDK17> .venv/bin/python scripts/check_jvm_preprocessing.py`. Uses production algorithms with a config-shape compilation stub, not the Android JSON parser. This verifies resizing/normalization/quality arithmetic for these fixtures; it does not verify JPEG decoding or target-device native inference.

## Physical Android verification

The connected REDMI Note 15 SE 5G (model26022PCACI, Android 16, arm64) ran ONNX Runtime 1.32.0 CPU. All27 raw-RGB and Float32 fixtures passed: maximum absolute logit error **0**, maximum probability error **1.15543337897e-07**, matching top-1, grouped malignancy score, quality gate and final outcomes. The six boundary cases passed. Source reports: `reports/android_parity_report.json` and `reports/android_verified_core_tests.log`.

The complete production ContentResolver-to-result route also passed **all 27 encoded files**:12 development PNGs plus15 synthetic cases, including EXIF rotation6. Max decoded RGB, tensor and logits error was0.0 for those fixtures. `reports/android_decode_report.json` records each result. This finite test set is not a guarantee for arbitrary consumer formats or camera images.

Android initially respected PNG color metadata that Pillow ignores, causing a real validation PNG to be rejected by the conservative gamut policy. The decoder now removes only PNG color-description chunks before decoding, preserving IDAT and critical chunks. All12 actual development PNGs then match frozen Python inputs. JPEG wide-gamut/transparent formats remain unverified and explicitly rejected. This restores the existing frozen raw-sample semantics; the model, thresholds and normalization were not changed.

### Additional perturbation failure retained

Full occlusion testing has a stricter limitation:5/12 maps exceed the original0.0001 signed-score tolerance. Checksummed worst-cell input tensors and gray-fill Float32 bits match across all 12 references, yet native logits can differ by **0.0653361801636**. The frozen graph's final output quantization scale is approximately0.06533606, so the observed discrepancy is approximately one output quantization step. This isolates the discrepancy to runtime execution rather than mask construction; the exact operator-level cause remains unproven. No tolerance was weakened or graph/threshold edited. See `reports/occlusion_diagnostic_comparison.json`. Basic27-fixture parity does **not** prove equivalence for all possible inputs. Mobile attribution remains experimental and disabled.
