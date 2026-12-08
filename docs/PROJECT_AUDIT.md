# DermaScan Edge AI — development audit

Audit date: 2026-12-08 (Asia/Kolkata). This audit reads existing artifacts; it does not rerun training, tune thresholds, or re-evaluate the held-out cohort. The frozen model and research evidence are preserved.

## Repository inventory

The working directory contains `data/`, `models/`, `notebooks/`, `results/`, and initially empty `src/`, `tests/`, `reports/`, and `android_app/` directories. No `.git` repository was present: `git status --short` returned “not a git repository”; no trustworthy clean/dirty baseline or historical commit identity can therefore be asserted. No project AGENTS.md or university report template was found during initial inspection. Documentation and engineering modules are being added without reorganizing research artifacts.

`notebooks/04_baseline_training.ipynb` is the principal 638-cell research record before this engineering work. `05_dataset_expansion_and_audit.ipynb` contains 104 cells of overlap auditing and V2 partition preparation. `06_progressive_medical_training.ipynb` was empty and cannot be parsed as a notebook; it is not evidence of a completed phase. Earlier GPU, EDA, and preprocessing notebooks remain in place.

## Completed evidence

Saved checkpoints and result CSVs support experiments in class weighting, ImageNet/HAM/MILK transfer, EfficientNet teachers, distillation, progressive transfer, patient-separated CV, cross-modal alignment, multitask learning, temperature calibration, binary thresholding, Grad-CAM, occlusion validation, corruption robustness, OOD baselines, full integer quantization, mixed-precision recovery, final training/export, and held-out evaluation. Saved artifacts show experiments were conducted; they do not prove every method improved performance.

Final training used 1,538 images from 928 patients and final validation 386 images from 235 patients. The independent held-out cohort has 325 images from 196 patients. The principal saved CSVs are `final_training_split.csv`, `final_validation_split.csv`, and `heldout_predictions.csv` under `results/`. Their patient IDs and image paths were verified pairwise disjoint. Pixel-level near-duplicate and pretraining-source review require separate evidence below.

## Verified deployment assets

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `models/final_deployment/exports/dermascan_mixed.onnx` | 4321063 | `6b1e6b5b1bf0fa65f1afbb458393941f00152bdfa55cdf212eece2608f508e50` |
| `models/final_deployment/exports/dermascan_fp32.onnx` | 6380354 | `673143f6f53f2204fb34240764645fcf6854399bead6041252060ea9e42f2f76` |
| `models/final_deployment/exports/dermascan_preprocessed.onnx` | 6106378 | `265c8c709dba5342c4245c197efbf3aff98fda6ae43378ebf4cb8e97df732c60` |
| `models/final_deployment/dermascan_final_best.pth` | 6229961 | `9ab90b6a1bd87fc44bedd6e2207fc56fb1fb1635743cb5f3253c9a4d8f210239` |

ONNX checker and ONNX Runtime CPU sessions successfully verified all three graphs: `image`, Float32 `[1,3,224,224]` → `logits`, Float32 `[1,6]`. Final PyTorch checkpoint metadata is `stage=fine_tuning`, `epoch=3`, validation macro F1 `0.5636285447431099`, with class order ACK/BCC/MEL/NEV/SCC/SEK. No weights or thresholds were changed.

## Actual preprocessing and parity status

Original definitions are in notebook04 cells (zero-based): `ResizeWithPadding` 10, transforms 11, dataset 13, image-quality 440, ONNX helpers 491. Existing Phase31.1 cells 634–637 produce 12 local validation tensors (two examples per class), with source/tensor checksums and expected outputs. Those initial fixtures contain no synthetic edge cases and no automated Python test suite. The new engineering work must extend coverage in a separate local artifact directory and retain original evidence.

The inference path calls `source.convert("RGB")` without EXIF transpose, whereas training `SkinLesionDataset` calls `ImageOps.exif_transpose`. This discrepancy is frozen reference behavior, not permission to silently correct deployment. Quality resolution differs from padded model input resolution. Pillow uses antialiased bilinear resampling for downsampling; a default Android Bitmap scaler cannot be assumed numerically equivalent. See `PREPROCESSING_SPECIFICATION.md` for the authoritative engineering specification and runtime tests.

## Leakage audit evidence and closure limits

Notebook05 computes exact file SHA and EXIF-aware pHash. It quarantines complete PAD patient groups, HAM lesion groups, and MILK lesion groups implicated in suspect overlap; preserves the original reserved test; rejects internal MILK exact duplicates; union-finds connected remaining MILK near-duplicate lesions into `audit_group`; and enforces disjoint lesion/group/ISIC/hash splits. Saved outputs include 186 original near-duplicate candidate pairs, 370 MILK cross-dataset pairs, 47 MILK development/benchmark pairs, and 11 residual MILK development near-pairs.

All 186 rows in `results/near_duplicate_decisions.csv` still say `unreviewed`. Conservative quarantine is meaningful protection but does not establish complete manual adjudication or exhaustive pretraining-source overlap closure. The pHash threshold of four is a heuristic and cannot detect all duplicates. Publication claims must distinguish identifiers/patient checks, heuristic duplicate exclusion, and unresolved audit closure.

## Bugs and risks

- Frozen JSON `validation.held_out_test_completed` remains false although `heldout_evaluation_summary.json` proves evaluation completed. Preserve the frozen file; document the discrepancy rather than rewriting history.
- Notebook state and repeated helper extraction caused historical NameErrors after shutdown. Modular reference code and isolated tests are needed; “Run All” can launch lengthy training or overwrite exports/results.
- Historical metadata CSVs and fixture manifest contain machine-specific absolute image paths. New tooling should resolve local paths without distributing patient data.
- Calibration did not uniformly improve ECE/NLL; cross-modal and multitask controls often have identical classifications. Treat null results as research findings.
- Full INT8 graphs are small but severely inaccurate. Mixed graph storage savings do not guarantee latency gains.
- Serious melanoma misses, zero SCC subtype recall, unsupported-image vulnerability, and rejection bias preclude clinical readiness.
- Dataset license/provenance closure and external Indian-population validation remain outstanding.

## Remaining engineering work

1. Phase31.1: exact reference specification, checksum verification, local real/synthetic fixtures, deterministic automated Python checks.
2. Phase31.2–31.4: native Android architecture, frozen-manifest parsing, CPU ORT session, tensor parity, deterministic image/quality parity, error/resource handling.
3. Phase31.5–31.6: experimental explainability and accessible research UI/camera/gallery. Attribution must stay experimental until verified.
4. Phase32: build/test where tooling is available; actual Redmi, airplane mode, latency/memory/battery/thermal measurements remain pending until observed.
5. Phase33: this evidence-based report, appendices, reproducible engineering instructions, verified references, and explicit pending statuses.

## File ownership and additions

Python engineering modules belong under `src/` with tests under `tests/`; local private fixtures remain excluded from distribution. Android work belongs in the existing dedicated app workspace, adapted by the Android audit. New documentation includes all files requested in the master prompt. Exact completion status, commands, blockers, and actual verification results are recorded in `DEVELOPMENT_LOG.md`, `TEST_REPORT.md`, `INFERENCE_PARITY_REPORT.md`, and `MOBILE_BENCHMARK.md`; do not infer Android success from this research audit.
