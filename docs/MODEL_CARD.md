# Model card — DermaScan Edge AI 1.0-research

## Intended use

Offline image-classification engineering and medical-AI capstone research. The model is not clinically validated, does not diagnose patients, cannot rule out cancer, and must not be used to delay professional assessment. Images should be supported lesion photographs under the experimental protocol; unsupported-input detection is not validated.

## Frozen artifact and contract

- Architecture: torchvision MobileNetV3-Small; 1,524,006 parameters.
- Initialization: MILK10k clinical pretraining; final PAD fine-tuning checkpoint selected at fine_tuning epoch3.
- Deployment: `models/final_deployment/exports/dermascan_mixed.onnx`, 4,321,063 bytes.
- SHA-256: `6b1e6b5b1bf0fa65f1afbb458393941f00152bdfa55cdf212eece2608f508e50`.
- Configuration: same export directory, `deployment_config.json`; version `1.0-research`.
- Input: `image`, Float32 `[1,3,224,224]`, RGB, NCHW; output: `logits`, Float32 `[1,6]`.
- Classes in exact order: ACK (actinic keratosis), BCC (basal cell carcinoma), MEL (melanoma), NEV (nevus), SCC (squamous cell carcinoma), SEK (seborrheic keratosis).
- Malignant IDs `[1,2,4]`; grouped score is the sum of their softmax outputs; temperature 1.0.
- Frozen threshold: 0.3902595639228821, inclusive `>=`.
- Quality: sharpness >=13.274421334266663, dark fraction <=0.0, bright fraction <=0.025. Failed quality means unresolved. Passing quality does not prove a skin lesion is supported.
- No automatic confidence rejection; no validated OOD gate.

The original model/configuration remain unchanged. Do not infer a new model version from engineering code changes. Inference ignores EXIF rotation in the Python reference; training handles it. Preserve that difference in parity tests; any correction requires separately versioned evaluation.

## Training/evaluation provenance

Final train 1,538 images/928 patients; validation 386/235; test 325/196. Sources are HAM10000 (explored pretraining), MILK10k (selected clinical initialization), and PAD-UFES-20 (target adaptation). Conservative overlap quarantine and grouped partitions are documented, but all 186 original manual near-duplicate decision rows remain unreviewed. All final split patient IDs/image paths were verified disjoint.

## Held-out measurements

| Accuracy | Macro F1 | Balanced Accuracy | MEL Recall | SCC Recall | BCC Recall | Malignant AUROC | Malignant Average Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.680000 | 0.512623 | 0.513965 | 0.285714 | 0.000000 | 0.789916 | 0.891124 | 0.869356 |

| Class | Images | Correct Classifications | Recall | Flagged | Not Flagged | Unresolved | Flag Rate | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACK | 104 | 83 | 0.798077 | 34 | 68 | 2 | 0.326923 | 0.980769 |
| BCC | 119 | 94 | 0.789916 | 105 | 10 | 4 | 0.882353 | 0.966387 |
| MEL | 7 | 2 | 0.285714 | 2 | 5 | 0 | 0.285714 | 1.000000 |
| NEV | 35 | 30 | 0.857143 | 2 | 24 | 9 | 0.057143 | 0.742857 |
| SCC | 26 | 0 | 0.000000 | 21 | 5 | 0 | 0.807692 | 1.000000 |
| SEK | 34 | 12 | 0.352941 | 6 | 26 | 2 | 0.176471 | 0.941176 |

| Metric | Estimate | Lower 95% CI | Upper 95% CI | Valid Replicates |
| --- | --- | --- | --- | --- |
| Accuracy | 0.680000 | 0.619575 | 0.734763 | 2000 |
| Macro F1 | 0.512623 | 0.420143 | 0.585792 | 1988 |
| AUROC | 0.891124 | 0.850980 | 0.926350 | 2000 |
| Malignant Flag Rate | 0.842105 | 0.770174 | 0.902444 | 2000 |
| Other False Flag Rate | 0.242775 | 0.180393 | 0.308140 | 2000 |
| Coverage | 0.947692 | 0.920731 | 0.971061 | 2000 |

Raw malignancy sensitivity/specifity are 0.868421/0.751445; complete system flag rate is 0.842105 and other false flag rate 0.242775. Quality coverage 0.947692; accepted accuracy 0.675325. Malignant accounting: 152 total, 128 flagged, 20 missed, four unresolved. Other accounting: 173 total, 42 flagged, 118 not flagged, 13 unresolved.

## Failure cases and distribution limits

Five of seven melanoma images were missed. SCC subtype recall was zero. The 90% held-out flag target was not met. Small minority class counts produce substantial uncertainty; this is not evidence of safe deployment on other populations, Indian skin tones, or arbitrary phone cameras. Quality rejection can bias accepted results. Class confidence, entropy, and grouped scores are outputs of a model, not calibrated patient disease risks. Mobile preprocessing, explanation faithfulness, and actual-device performance need separate verification.

## Deployment status

ONNX integrity/shape and reference CPU inference were verified. The frozen manifest has stale `held_out_test_completed=false`; external results prove held-out completion without rewriting the manifest. It correctly retains research-only and no-clinical-validation status. Consult `INFERENCE_PARITY_REPORT.md` and `MOBILE_BENCHMARK.md` for current Android evidence; the initial audit did not observe a physical Redmi run.

## Change control

Do not retrain, re-export, replace the model, tune thresholds on held-out images, or silently alter preprocessing. Improvements require new independent validation/test data. Patient images, metadata, and derived fixture tensors stay local pending license/privacy review.
