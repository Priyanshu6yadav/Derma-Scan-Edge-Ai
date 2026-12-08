# Mobile benchmark results and remaining tests

Measured on 2026-12-08 using the connected **REDMI Note 15 SE 5G**, device model26022PCACI, Xiaomi, SoC SM6475, Android 16, arm64-v8a, security patch2026-10-01. OS-visible RAM is5,501,540kB. ONNX Runtime 1.32.0, CPUExecutionProvider, inter-op1, intra-op1 or2. These are physical-phone measurements, not emulator or Mac timings.

The benchmark used a development reference image already decoded into RGB. Five warmup inferences and30 measured repeats per thread configuration; model initialization and first inference are separate observations. The original benchmark ran the universal debug package; the final arm64-only package retains identical model/runtime native code. Both package sizes are recorded below.

| CPU threads | Inference mean ms | Median | Population SD | P95 | Min | Max | RGB-to-result mean ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18.676 | 18.627 | 0.155 | 19.080 | 18.460 | 19.145 | 96.585 |
| 2 | 15.262 | 15.251 | 0.155 | 15.463 | 14.961 | 15.747 | 92.842 |

**RGB-to-result excludes file decoding and UI rendering.** It includes deterministic preprocessing, quality, inference and postprocessing. This does not establish end-to-end camera or arbitrary gallery-image latency. Raw per-iteration samples and stage statistics are preserved in `reports/android_benchmark.json`. P95 uses nearest rank.

- CPU 1: model initialization 36.547ms; first inference 18.694ms; native allocated-heap snapshot 35,354,544bytes; process PSS snapshot 136,822kB.
- CPU 2: model initialization 36.690ms; first inference 15.406ms; native allocated-heap snapshot 35,487,552bytes; process PSS snapshot 139,639kB.

Final arm64 debug APK: **54,102,755 bytes** (54.103 MB). Earlier arm64 debug APK (prior to CameraX resolution-selector and lifecycle navigation update): 54,045,608 bytes. Initial arm64+x86_64 debug APK: 99,227,505 bytes. Model remains 4,321,063 bytes; model size is not APK size. Final package hash `047b7db6e1423b6b93a44df13f92ac939643e84650e04090094828a4e26c9563`. No private tensor fixtures are in the ordinary APK. Installed-code-size observations are under `reports/local/android_installed_code_size.txt`; these are not a cross-device estimate.

ADB cold-process launch observations were 1520 ms initially, 1705 ms for an intermediate arm64 package, 1739 ms for the decoder-fixed package, and 1783 ms for the final camera/lifecycle package. These single observations are **not** a startup distribution or mean. Model initialization measurements are distinct. Single-shot live CameraX capture on the connected phone measured `86.073 ms` local model inference and `634.436 ms` end-to-end image-to-result latency (single capture, not a benchmark distribution). App-specific crash log after launch and live UI tests was empty.

The raw fixture parity test also passed in airplane mode; the original airplane setting was restored. Core merged-manifest/device tests verify absence of INTERNET, ACCESS_NETWORK_STATE and ONNX telemetry startup provider. See `reports/android_verified_core_tests.log`, `reports/android_airplane_parity.log`, and private setting snapshots.

## Attribution benchmark limitation

Occlusion requires50 model calls per image. Phone timings are retained per example in `reports/android_occlusion_report.json`, but strict parity failed on5/12 development attribution maps (maximum signed target-score difference0.015433688). It stays disabled in the UI. Do not report this as a verified explanation feature.

## Pending measurements

Peak and sustained memory under extended camera/gallery/lifecycle use, battery consumption, thermal behavior, larger timing cohorts, cold-start distributions, and alternative-provider comparisons remain pending. The PSS/native snapshots are not leak or peak-memory measurements. Core30-repeat CPU inference is fast on the measured fixture; it does not establish timing or reliability for every consumer image.
