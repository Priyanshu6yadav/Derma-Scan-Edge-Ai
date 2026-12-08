# Research findings

This record distinguishes exploratory validation, grouped cross-validation, final model selection, and held-out evaluation. Comparisons from different partition versions are not controlled head-to-head experiments. All numbers below come from saved artifacts; no training or threshold tuning was repeated.

## Transfer and regularization

`regularization_experiments.csv` reports macro F1 0.534380 with full inverse-frequency weighting and 0.576318 with square-root weighting. `domain_transfer_results.csv` reports 0.534811 for ImageNet control and 0.620951 for HAM medical transfer on the earlier partition. These motivate experiments rather than proving universal superiority.

`knowledge_distillation_results.csv` shows CE control macro F1 0.623373 versus distilled 0.620951. Distillation selected epoch zero: the preserved initial model was retained. Do not report an improvement from distillation.

V2 single-split comparisons:

| Experiment | Accuracy | Macro F1 | Balanced Accuracy | MEL Recall | SCC Recall |
| --- | --- | --- | --- | --- | --- |
| A_imagenet_pad | 0.654206 | 0.564231 | 0.546972 | 0.375000 | 0.148148 |
| B_ham_pad | 0.682243 | 0.599973 | 0.585858 | 0.375000 | 0.148148 |
| C_milk_pad | 0.688474 | 0.595958 | 0.583013 | 0.375000 | 0.185185 |
| D_ham_milk_pad | 0.669782 | 0.623910 | 0.618402 | 0.500000 | 0.222222 |

Three-fold patient-separated development means (`patient_cv_results.csv`):

| Model | Accuracy | Macro F1 | Balanced Accuracy | MEL Recall | SCC Recall |
| --- | --- | --- | --- | --- | --- |
| A_imagenet | 0.616419 | 0.514576 | 0.507864 | 0.400000 | 0.113208 |
| C_milk | 0.653324 | 0.564437 | 0.560253 | 0.488889 | 0.163522 |
| D_progressive | 0.635650 | 0.562111 | 0.554396 | 0.511111 | 0.138365 |

MILK transfer has the highest mean accuracy/macro F1 among these three CV pipelines. Progressive HAM→MILK transfer had the highest V2 single-split F1 but did not outperform clinical-only transfer on mean CV F1. Fold variation and repeated development selection limit claims.

## Cross-modal and multitask null results

`crossmodal_cv_results.csv` reports identical fold classification metrics for E CE-control and F alignment in all three folds. `multitask_cv_results.csv` also reports identical six-class classification metrics for G single-task and H multitask, with small differences in grouped scores and separate binary-head performance. These findings do not demonstrate a classification benefit. Preserve corresponding checkpoints and source-loss implementations for diagnosis of retained initial states and transfer behavior.

## Calibration and quality

`complete_calibration_results.csv` shows original mean ECE approximately 0.058593 versus 0.061865 calibrated in `calibration_cv_summary.csv`. Calibration did not consistently help. Threshold fitting increased flag sensitivity at a specificity cost; final deployment keeps temperature 1.0. Frozen quality criteria were selected on validation originals/corruptions with at least 95% original and malignant coverage, not on held-out data.

`quality_robustness_summary.csv` includes an initial combined quality/confidence configuration with only 0.7510 original coverage and complete blur rejection. Coverage and complete-system denominators are necessary: accepted accuracy can conceal unresolved malignant cases. The final system disables automatic confidence rejection and counts unresolved cases separately.

## Explainability

Grad-CAM research outputs and quantitative occlusion outputs are present. The audit sampled 12 images per class per fold (216 candidates), separately recorded flat maps, occluded ten of 49 spatial cells, compared high/low attribution to five random selections, and used both normalized-mean and blur replacement. In `occlusion_summary.csv`, average high-minus-random malignancy log-odds decrease is 1.067581 for mean replacement and 1.320572 for blur. Negative individual decreases and flat maps remain valid. These are perturbation-faithfulness checks on development models, not lesion segmentation or clinical verification; mobile explanations must be independently tested on the frozen classifier.

## OOD and compression failures

The CIFAR far-OOD baseline has MSP AUROC 0.6332–0.7580 and entropy AUROC 0.6830–0.8280 across folds (`ood_baseline_results.csv`). It does not validate rejection of unsupported skin disorders or arbitrary consumer images. Automatic confidence rejection and validated OOD rejection remain disabled/unavailable.

Full INT8 comparison (`edge_evaluation_results.csv`) produced severe classification collapse, despite ~68% size reduction (`edge_compression_results.csv`). Recovery variants also failed; smaller artifacts cannot be considered acceptable without output checks. Selected mixed precision preserves many sensitive operations in floating point. Final validation agreement is 0.987047, with macro F1 0.555849 versus FP32 0.563629; one additional SCC subtype error remains within the historical acceptance policy. Model size is reduced by 32.2755% versus original FP32. Mac CPU inference-only timings in `mixed_benchmark_results.csv` do not show a universal speedup and are not phone benchmarks.

## Frozen held-out evaluation

Sources: `heldout_evaluation_summary.json`, `heldout_class_reliability.csv`, `heldout_confidence_intervals.csv`. The model and thresholds were frozen before this cohort was evaluated.

| Accuracy | Macro F1 | Balanced Accuracy | MEL Recall | SCC Recall | BCC Recall | Malignant AUROC | Malignant Average Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.680000 | 0.512623 | 0.513965 | 0.285714 | 0.000000 | 0.789916 | 0.891124 | 0.869356 |

Complete-system metrics:

| Threshold | Coverage | Accepted Accuracy | Malignant Flagged | Malignant Missed | Malignant Unresolved | Malignant Flag Rate | Malignant Miss Rate | Malignant Unresolved Rate | Other Flagged | Other Not Flagged | Other Unresolved | Other False Flag Rate | Other Not Flagged Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.390260 | 0.947692 | 0.675325 | 128 | 20 | 4 | 0.842105 | 0.131579 | 0.026316 | 42 | 118 | 13 | 0.242775 | 0.682081 |

Class-specific outcomes:

| Class | Images | Correct Classifications | Recall | Flagged | Not Flagged | Unresolved | Flag Rate | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACK | 104 | 83 | 0.798077 | 34 | 68 | 2 | 0.326923 | 0.980769 |
| BCC | 119 | 94 | 0.789916 | 105 | 10 | 4 | 0.882353 | 0.966387 |
| MEL | 7 | 2 | 0.285714 | 2 | 5 | 0 | 0.285714 | 1.000000 |
| NEV | 35 | 30 | 0.857143 | 2 | 24 | 9 | 0.057143 | 0.742857 |
| SCC | 26 | 0 | 0.000000 | 21 | 5 | 0 | 0.807692 | 1.000000 |
| SEK | 34 | 12 | 0.352941 | 6 | 26 | 2 | 0.176471 | 0.941176 |

Patient-group percentile intervals:

| Metric | Estimate | Lower 95% CI | Upper 95% CI | Valid Replicates |
| --- | --- | --- | --- | --- |
| Accuracy | 0.680000 | 0.619575 | 0.734763 | 2000 |
| Macro F1 | 0.512623 | 0.420143 | 0.585792 | 1988 |
| AUROC | 0.891124 | 0.850980 | 0.926350 | 2000 |
| Malignant Flag Rate | 0.842105 | 0.770174 | 0.902444 | 2000 |
| Other False Flag Rate | 0.242775 | 0.180393 | 0.308140 | 2000 |
| Coverage | 0.947692 | 0.920731 | 0.971061 | 2000 |

All 325 images and 196 patients contribute to the cohort accounting. Raw sensitivity ignores quality rejection; complete-system malignant flag rate counts all malignant images. Five of seven MEL images were neither flagged nor correctly classified; all 26 SCC subtype predictions were wrong although 21 SCC images were grouped-malignancy flagged. The 90% flagging target was not achieved: 128/152=0.842105. Quality rejection disproportionately affects NEV coverage (26/35 accepted) relative to other classes. Bootstrap intervals quantify within-cohort sampling uncertainty, not geographic or device generalization.

No claim of cancer exclusion, clinical readiness, Indian-population validity, or reliable unsupported-image detection follows from these results. Further model improvement requires a new independent test cohort.
