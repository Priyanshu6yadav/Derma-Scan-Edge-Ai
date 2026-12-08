# Experimental mobile attribution

The existing notebook Grad-CAM uses gradients from PyTorch and is not automatically available from the frozen inference-only ONNX graph. The frozen graph is not changed or replaced here.

The selected engineering experiment is constant-gray **occlusion sensitivity** on the model's 224×224 normalized input, with a 7×7 grid of disjoint 32×32 patches. For the baseline top-1 target class, replace one patch at a time with the same RGB128 normalized by the frozen mean/std and record `original target probability - perturbed target probability`. Retain signed differences: negative values indicate that removing that region increased the target score. Do not relabel this Grad-CAM or lesion segmentation.

`src/dermascan_edge/attribution.py` implements the reference without modifying the input tensor or model. It requires 50 model evaluations including baseline. A mobile implementation must support cancellation between native calls and remain off the UI thread. Normalized positive overlays are a visualization of score change, not proof of malignancy; uniform/negative maps should not be painted as positive evidence.

## Development-only evaluation

`scripts/validate_occlusion.py` uses the existing 12 development-validation tensors (two per class), never held-out test images. Delete an equal number of high-attribution, low-attribution, or fixed-seed random grid cells (10/49 cells, approximately 20%). Compare the resulting target-score drop. On this small set:

- High-attribution deletion exceeds random deletion on **10/12** images.
- High-attribution deletion exceeds low-attribution deletion on **12/12** images.

Full signed maps and host reference latencies are local at `models/final_deployment/exports/android_parity_v2/occlusion_reference.json`. A unit test uses a known localized predictor to verify attribution location and absence of in-place modification. This is an engineering sanity check on a selected development subset, not statistical faithfulness validation, external testing or a clinical explanation.

Phone attribution parity and latency are not inferred from these host results. Until measured, the UI should retain an experimental/unavailable attribution message instead of inventing a heatmap. Normal inference and explanation performance are benchmarked separately. At 49 additional forward passes, explanations may be substantially slower than ordinary inference.

Background: Matthew D. Zeiler and Rob Fergus, *Visualizing and Understanding Convolutional Networks*, ECCV 2014, [arXiv:1311.2901](https://arxiv.org/abs/1311.2901). Existing research Grad-CAM and quantitative attribution outcomes remain documented separately in `RESEARCH_FINDINGS.md`; occlusion does not replace those experiments.

## Physical phone result: feature remains disabled

The Kotlin method and native model were executed on all 12 private development references. Five maps fail the unchanged0.0001 signed target-score tolerance, maximum error0.015433688. Worst-cell masked tensor hashes and Float32 gray-fill bits match Python for all 12. Differences in native logits reach0.06533618, approximately one final output quantization step (model `logits_scale`≈0.06533606). This supports a runtime numerical discrepancy rather than a masking implementation error; exact operator-level attribution is not established.

Retained evidence: `reports/android_occlusion_initial_report.json`, `reports/android_occlusion_report.json`, `reports/occlusion_diagnostic_comparison.json`, and failed instrumentation logs. `scripts/analyze_phone_occlusion.py` reproduces the tensor/hash/logit comparison. No frozen model or threshold was changed, and no tolerance relaxed. The app displays attribution as unavailable, which is preferable to an apparently convincing unverified heatmap.
