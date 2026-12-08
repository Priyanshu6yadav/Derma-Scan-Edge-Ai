# Experiment registry

All evidence paths below are relative to `results/`, except the final explicitly relative model path. Preserve CSVs and checkpoints. Original notebook cells can be located by function names/headings; zero-based indices in the audit describe the pre-engineering notebook and may shift after edits.

| Experiment | Evidence | Evaluation scope | Finding/status |
| --- | --- | --- | --- |
| Baseline/weighting | regularization_experiments.csv | Earlier split | Square-root weighted CE outperformed full weighting in this comparison |
| Medical transfer | domain_transfer_results.csv | Earlier split | HAM transfer improved validation F1 over ImageNet control |
| EfficientNet teacher | teacher_comparison.csv | Earlier split | Higher F1; larger model is not final deployment architecture |
| Distillation | knowledge_distillation_results.csv | Earlier split | No gain; distilled selected initial checkpoint epoch0 |
| V2 progressive transfer | progressive_v2_results.csv | V2 PAD train/val | D best single-split F1; C best accuracy |
| Patient-group CV | patient_cv_results.csv | Three outer folds; 1924 images | C MILK best mean accuracy/F1 of A/C/D |
| Cross-modal alignment | crossmodal_cv_results.csv | Same patient folds | E/F classification metrics identical |
| Multitask malignancy head | multitask_cv_results.csv | Same patient folds | G/H six-class metrics identical |
| Temperature and thresholds | complete_calibration_results.csv | Inner fitting / outer evaluation | Calibration no consistent ECE gain; threshold trades specificity |
| Grad-CAM | gradcam_audit.csv | 12 selected OOF examples | Gradient-based maps for class and grouped log odds |
| Attribution faithfulness | occlusion_audit.csv | 216 balanced candidates | High/low/random occlusion, flat maps logged separately |
| Quality/corruption | quality_robustness_audit.csv | Development corruptions | Coverage and unresolved outcomes explicitly measured |
| Quality optimization | optimized_quality_summary.csv | Inner fitting / outer evaluation | Coverage constraints; selection bias remains |
| OOD baseline | ood_baseline_results.csv | 300 CIFAR images reused by fold | Insufficient for real unsupported-image gate |
| Full integer quantization | edge_evaluation_results.csv | Fold models | Major failure despite storage reduction |
| Quantization recovery | quantization_recovery_results.csv | Engineering development comparison | Multiple unsuccessful variants retained |
| Mixed precision CV | mixed_cv_results.csv | Fold models | High agreement; final acceptance still separately checked |
| Host CPU benchmarks | mixed_benchmark_results.csv | Mac inference only | Not Android end-to-end timing |
| Final training | final_training_history.csv | 1538 train / 386 validation | Selected fine_tuning epoch3 |
| Final export/parity | final_onnx_parity.csv | 386 validation images | Original FP32/processed graph numerical parity |
| Final precision selection | final_precision_comparison.csv | 386 validation images | Mixed selected with measured small degradation |
| Frozen threshold | final_threshold_validation.csv | 386 validation images | No held-out tuning |
| Held-out evaluation | heldout_evaluation_summary.json | 325 images / 196 patients | Frozen final system; melanoma/SCC limitations |
| Patient bootstrap | heldout_confidence_intervals.csv | 2000 group draws | F1 1988 valid all-class replicates |
| Initial Android parity fixtures | ../models/final_deployment/exports/android_parity/manifest.json | 12 validation images | Two per class; Android execution not proved |

See `RESEARCH_FINDINGS.md` for numerical comparisons and `CAPSTONE_REPORT.md` for mathematical details. A saved file is evidence of a reported result, not independent reproduction.
