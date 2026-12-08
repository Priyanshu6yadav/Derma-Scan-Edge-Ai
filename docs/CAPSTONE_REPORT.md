# DermaScan Edge AI — technical capstone report

**An explainable, lightweight and reliability-aware offline skin lesion assessment research system for smartphones**

Evidence snapshot: 2026-12-08, Asia/Kolkata. This is report-ready technical documentation, with no invented university, degree, supervisor, approval, or author information. No university template was found. It records completed research and explicitly separates pending Android/device verification. Tables derive from repository artifacts, with sources beside the relevant claims. The frozen model and thresholds are unchanged.

## 1. Abstract

This capstone studies local smartphone execution of a compressed six-class skin-lesion classifier with quality-aware research outcomes. It compares ImageNet initialization, medical-domain transfer, knowledge distillation, progressive transfer, cross-modal feature alignment, multitask learning, calibration, and model compression. The selected MobileNetV3-Small has 1,524,006 parameters and starts from MILK10k clinical pretraining before PAD-UFES-20 adaptation. Mixed-precision ONNX reduces storage from 6.380354 MB to 4.321063 MB while preserving 98.70% validation prediction agreement with FP32. A frozen 325-image, 196-patient held-out evaluation reports accuracy 0.6800, macro F1 0.5126, AUROC 0.8911, and complete-system malignant flag rate 0.8421. Five of seven melanoma images were missed and SCC subtype recall was zero. Results support an engineering feasibility study, not clinical readiness. The Android work must verify exact image/tensor/decision parity and actual-device offline performance; host inference benchmarks do not establish phone behavior.

## 2. Introduction

The project asks whether a small convolutional classifier can execute fully locally on an ordinary phone with an explicit quality gate, transparent model scores, and documented failure modes. Offline execution reduces the need to transmit photographs and avoids inference-service dependency. It does not remove dataset bias or make image classification medically reliable. The final product is a research prototype with professional-assessment messaging.

## 3. Problem statement

Given a photograph, produce six logits in a fixed class order, grouped-malignancy output, quality measurements, uncertainty diagnostics, and a three-state outcome: flagged, not flagged, or unresolved. Maintain the exact numerical behavior evaluated in Python when implementing Android. The system does not detect whether arbitrary imagery is a supported lesion, does not segment lesions, and does not establish a clinical diagnosis.

## 4. Research motivation

A compact on-device model could demonstrate affordable, private computation without specialist imaging hardware or a backend. The difficult issues are generalization from curated data, extreme class imbalance, changing camera conditions, reliable preprocessing, quantization damage, and false reassurance. This work treats unsuccessful experiments and harmful subgroup behavior as central findings.

## 5. Research objectives

Investigate medical pretraining versus ImageNet controls; prevent patient/lesion and duplicate overlap; compare three-fold target-domain pipelines; quantify calibration, quality rejection, and subtype errors; compress without hiding changed predictions; freeze the model before held-out evaluation; and implement a reproducible Android research path. External and clinical validation are future objectives, not achieved outcomes.

## 6. Literature review

MobileNetV3 combines mobile-oriented architecture design with efficient convolutional blocks; it informs the deployment choice rather than guaranteeing this project's speed or accuracy [Howard et al., 2019](https://arxiv.org/abs/1905.02244). EfficientNet studies coordinated architecture scaling and supplies the larger teacher baseline [Tan and Le, 2019](https://proceedings.mlr.press/v97/tan19a.html). Channel recalibration is explained by squeeze-and-excitation [Hu, Shen and Sun, 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html).

Knowledge distillation provides soft teacher targets [Hinton, Vinyals and Dean, 2015](https://arxiv.org/abs/1503.02531). Temperature scaling is a postprocessing calibration method [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html). Grad-CAM derives coarse attribution from feature gradients [Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391). Integer quantization introduces scale/zero-point representations but requires empirical accuracy checks [Jacob et al., 2018](https://arxiv.org/abs/1712.05877).

Dermoscopic and clinical images have different acquisition settings. HAM10000 provides a multi-source dermatoscopic resource [Tschandl, Rosendahl and Kittler, 2018](https://doi.org/10.1038/sdata.2018.161); PAD-UFES-20 provides smartphone clinical images [Pacheco et al., 2020](https://pubmed.ncbi.nlm.nih.gov/32939378/). The official MILK10k benchmark describes paired clinical/dermoscopic inputs and eleven classes [ISIC MILK10k](https://challenge.isic-archive.com/landing/milk10k/). These papers justify candidate methods and dataset descriptions; this project's outcomes must be read from local results rather than borrowed performance claims.

## 7. Existing system limitations

Cloud dependence creates connectivity and data-transfer requirements. Larger teachers exceed the desired compact deployment footprint. A classifier trained on curated lesion images can confidently score unrelated photographs. Quality gating may reject difficult patients. Optimistic development comparisons can be affected by repeated model selection. Generic Android resizing can introduce errors even with a bit-identical ONNX file. None of these issues is solved merely by generating an APK.

## 8. Proposed system

The pipeline is local image decode → frozen RGB/resize/padding/normalization → CPU ONNX session → stable softmax/grouped score/entropy → quality-aware decision → research interface. Quality uses a distinct unpadded grayscale path. Configuration is read from the frozen JSON manifest. Attribution, if verified, is an optional separately benchmarked module and cannot alter the classification artifact. Technical architecture/status belongs in `ANDROID_ARCHITECTURE.md` and `INFERENCE_PARITY_REPORT.md`.

## 9. Dataset descriptions

HAM10000 contains 10,015 original dermoscopic images across seven categories; multiple images may share a lesion. PAD-UFES-20 contains 2,298 original smartphone clinical images across six categories and requires patient grouping. MILK10k has 5,240 labeled development lesions with paired views (10,480 images), eleven categories, and metadata including image concept scores. Its separate blind benchmark is not this project's final PAD test cohort.

The V2 MILK clinical partitions retain 4,066 training and 1,018 validation lesions after quarantine; paired files contain twice as many rows. Final target training/validation/test sizes are 1,538/386/325. Class spaces are not interchangeable: heads are replaced during transfer rather than treating eleven MILK labels as six PAD labels.

## 10. Exploratory data analysis

Notebook02 covers initial exploration; notebook05 inspects MILK class, skin-tone, and MONET artifact distributions. `milk_artifact_analysis.png` preserves concept associations. Skin-tone metadata is coded 0–5 and is not Fitzpatrick type. Pen markings, hair, and acquisition artifacts may correlate with labels and become shortcuts. The analysis does not establish representativeness of Indian populations or controlled fairness across tones. Use metadata/source figures directly in the final presentation rather than creating unsupported demographic claims.

## 11. Data preprocessing

`ResizeWithPadding` in notebook04 uses Pillow `ImageOps.pad` with bilinear interpolation and gray `(128,128,128)`. The model transform produces 224×224 RGB, divides uint8 values by 255, applies ImageNet channel mean/std, and emits Float32 NCHW. Channel means are 0.485/0.456/0.406 and standard deviations 0.229/0.224/0.225. Deployment `load_edge_input` converts to RGB without EXIF transpose. Training `SkinLesionDataset` corrects EXIF orientation. This discrepancy is documented and preserved; it must not be silently corrected after evaluation. See `PREPROCESSING_SPECIFICATION.md` for exact rounding, resampling, grayscale, and edge behavior.

Training augmentation uses horizontal/vertical flips, ±15° bilinear rotation with gray fill, and mild brightness/contrast jitter. Validation is deterministic. Augmentation creates transformed training samples rather than independent clinical observations.

## 12. Class imbalance analysis

For training count N, C classes and class count n_c, the original inverse-frequency weight is w_c=N/(C n_c); the selected reusable engine uses its square root. PyTorch weighted mean cross entropy is:

$$L_{CE}=-\frac{\sum_i w_{y_i}\log p_{i,y_i}}{\sum_i w_{y_i}}.$$

This denominator matters: averaging batch losses by batch size would not match weighted global loss. The implementation aggregates by the sum of target-class weights. `make_loaders` shuffles training with a seeded generator and does not use weighted sampling. In the earlier split comparison, square-root weighting gave macro F1 0.576318 versus 0.534380 full weighting (`regularization_experiments.csv`). It is not proof of universal superiority.

## 13. Data leakage prevention

Exact hashes, pHash Hamming distance ≤4, group quarantine, and connected MILK audit groups are implemented in notebook05. PAD patient and HAM lesion groups implicated in overlap are excluded from development. MILK suspected cross-dataset/benchmark overlaps quarantine whole lesions. Remaining near-related lesions are unioned before group splitting. Final train/validation/test patient IDs and paths were verified disjoint.

Manual near-duplicate review remains unfinished: all 186 decisions say unreviewed. Conservative exclusion is useful but does not prove exhaustive similarity or source-overlap closure. Hashes cannot capture all transformations. See `PROJECT_AUDIT.md`; avoid an unqualified “zero leakage” statement.

## 14. Medical-domain transfer learning

`build_model(num_classes, source_checkpoint)` transfers all compatible MobileNet weights except the final output layer, resets the seed, creates a new head, and uses dropout 0.3. Early HAM transfer improved earlier validation F1 from 0.534811 to 0.620951 (`domain_transfer_results.csv`), but different partition versions cannot be pooled as one controlled comparison. The selected final initialization is MILK clinical, followed by target PAD adaptation.

## 15. MobileNetV3 architecture

The six-class torchvision MobileNetV3-Small has 1,524,006 parameters. It uses efficient inverted residual and depthwise operations, channel attention, and a small classifier. A conventional convolution is:

$$Y_{o,h,w}=b_o+\sum_{c,u,v}W_{o,c,u,v}X_{c,h+u,w+v}.$$

Ignoring bias, ordinary K×K convolution costs K² C_in C_out multiply-accumulates per output position. Depthwise plus pointwise costs K² C_in+C_in C_out. Lower arithmetic count does not guarantee lower latency because memory access, operator fusion, and quantize/dequantize overhead matter.

Squeeze averages spatial features z_c=(HW)^{-1}Σ_{h,w}X_{c,h,w}; excitation maps z to gates s and scales X by s_c. Exact library nonlinearities/configuration must follow the actual exported graph, not a generic equation.

## 16. EfficientNet-B0 architecture

`build_teacher` creates torchvision EfficientNet-B0 with ImageNet initialization, replaces its output head, and sets classifier dropout to 0.3. Transfer excludes final classifier weights when class spaces differ. The earlier PAD teacher achieved validation F1 0.646943 (`teacher_comparison.csv`) compared with 0.620951 for the transfer student. The model is an experimental teacher rather than the final compact classifier. Paired MILK dermoscopic training supplied cross-modal feature targets.

## 17. Knowledge distillation

Notebook04 `distillation_loss` implements:

$$L=(1-\alpha)L_{CE}+\alpha T^2\frac{1}{B}\sum_i D_{KL}(p_t^{(T)}\Vert p_s^{(T)}).$$

Teacher probabilities and student log-probabilities use logits divided by T. PyTorch `batchmean` KL supplies the per-batch reduction; the experiment compares α=0 versus 0.25 with T=2. `knowledge_distillation_results.csv` shows CE-control F1 0.623373 and distilled F1 0.620951, with distilled best epoch zero. Preserving an initial checkpoint prevented degradation, and the result does not demonstrate a distillation gain.

## 18. Progressive transfer learning

The V2 single-split experiments compare A ImageNet→PAD, B HAM→PAD, C MILK→PAD, and D HAM→MILK→PAD. All use shared two-stage functions and fixed target training settings. D has highest single-split macro F1 0.623910; C has highest single-split accuracy 0.688474 (`progressive_v2_results.csv`). Grouped CV changes the ranking; one favorable validation split cannot establish that more pretraining stages always help.

## 19. Cross-modal feature alignment

`CrossModalDataset` associates each clinical image with a dermoscopic teacher embedding by lesion ID. The data partitions keep paired modalities and audit groups together. The loss is:

$$L=L_{CE}+\lambda\frac{1}{B}\sum_i\left(1-\frac{g(f_c(x_i))\cdot f_d(z_i)}{\|g(f_c(x_i))\|\,\|f_d(z_i)\|}\right).$$

The implementation uses PyTorch cosine similarity with its numerical stabilization. The projection is auxiliary and is not deployed. At epoch6, control and alignment clinical validation F1 are both 0.318738 (`crossmodal_training.csv`). Outer PAD E/F classification metrics are identical in all folds (`crossmodal_cv_results.csv`). No improvement is claimed.

## 20. Multi-task learning

The shared backbone supplies a six-class head and binary malignancy head. `train_multitask_epoch` combines weighted CE with λ times binary cross entropy with logits; binary targets are membership in `[1,2,4]`. The target binary loss is:

$$L_{BCE}=B^{-1}\sum_i[-y_i\log\sigma(a_i)-(1-y_i)\log(1-\sigma(a_i))].$$

The stable logits implementation avoids explicitly taking logs of saturated sigmoid outputs. G/H mean six-class F1 are both 0.521985; grouped AUROC 0.843967/0.844023, while the H binary head averages AUROC 0.832184 (`multitask_cv_results.csv`). The binary head did not justify replacing the selected grouped-score pipeline.

## 21. Losses and optimization controls

The shared engine trains the last linear layer first, then selected final feature modules and the complete classifier with smaller feature learning rates. AdamW, plateau learning-rate scheduling, gradient clipping, and early stopping are explicit controls. `net.features.eval()` freezes feature BatchNorm statistics even while some feature weights receive gradients. For EfficientNet it also disables feature stochastic depth; this is a deliberate historical setup, not an optimized general recommendation.

The final model protocol uses its own two-stage code. It selects the best validation macro F1 across stages and saves only model/checkpoint metadata. A checkpoint is not a complete optimizer/scheduler/random-state training resume. Historical learning rates are not asserted to exactly replicate every earlier C experiment.

## 22. Patient-group cross-validation

Outer `StratifiedGroupKFold` uses three folds with seed42 and patient groups. A four-fold inner splitter uses seed42+fold, selecting the first inner split containing every class. It checks patient separation across train, inner validation, and outer evaluation. Final development totals 1,924 images. These folds support paired comparisons, not independent patient cohorts across every experiment.

Mean metrics from `patient_cv_results.csv`:

| Model | Accuracy | Macro F1 | Balanced Accuracy | MEL Recall | SCC Recall |
| --- | --- | --- | --- | --- | --- |
| A_imagenet | 0.616419 | 0.514576 | 0.507864 | 0.400000 | 0.113208 |
| C_milk | 0.653324 | 0.564437 | 0.560253 | 0.488889 | 0.163522 |
| D_progressive | 0.635650 | 0.562111 | 0.554396 | 0.511111 | 0.138365 |

C MILK has highest mean accuracy/F1; D progressive has higher mean melanoma recall but lower accuracy. Fold SD and shared development decisions need consideration. No statistical significance claim is made from these means alone.

## 23. Threshold optimization

Grouped score S=p_BCC+p_MEL+p_SCC. Notebook `fit_quality_aware_threshold` evaluates thresholds among accepted validation scores plus endpoints, requires complete-system malignant flag rate at least0.90, and selects the largest feasible threshold. Rejected malignant images remain in the denominator. The final mixed threshold is 0.3902595639228821, with inclusive comparison S≥t. It was frozen using validation, not tuned on test outcomes.

At the frozen gate, final validation has 165 malignant flagged, 12 missed, six unresolved; flag rate0.901639 and coverage0.953368 (`final_threshold_validation.csv`). This target did not transfer to the held-out cohort.

## 24. Calibration experiments

For logits z, temperature softmax is p_c=exp((z_c−m)/T)/Σ_j exp((z_j−m)/T), with m=max_j z_j. Subtracting m improves numerical stability without changing the mathematical result. `fit_temperature` minimizes multiclass NLL over logT∈[−3,3] and retains T=1 if fitting does not improve its objective.

For 15 fixed confidence bins B_m, ECE=Σ_m(|B_m|/N)|acc(B_m)−conf(B_m)|. Last-bin upper edge is inclusive. Binary Brier score is N^{-1}Σ_i(S_i−y_i)^2; this is not the multiclass Brier variant. Calibration mean ECE was slightly worse than original (0.061865 versus0.058593). Frozen T=1 therefore remains evidence-consistent; model scores are not patient disease probabilities.

## 25. Explainable AI

`DermaGradCAM.generate` extracts final spatial activations, detaches them with gradients enabled, and computes downstream gradients through pooling/classifier. Class mode targets the selected raw logit. Malignancy mode targets logsumexp(z_malignant/T)−logsumexp(z_other/T), equivalent to grouped probability log odds.

For feature channel k, α_k=(HW)^{-1}Σ_{h,w}∂s/∂A^k_{h,w}; CAM=ReLU(Σ_k α_k A^k). The map is bilinearly upsampled with `align_corners=False`, shifted by its minimum and divided by its maximum if nonzero. Attribution is not a segmentation mask. Research files include twelve audited examples under `results/gradcam/` and `gradcam_audit.csv`.

## 26. Quantitative attribution evaluation

The balanced audit selected 216 candidates (12 per class per fold). Seven flat maps were excluded from ranking and logged. The remaining209 images yield418 rows across mean/blur replacements. A7×7 grid ranks regions by pooled attribution; ten highest, ten lowest, and five random ten-region masks are compared at equal area. Mean replacement is zero in normalized space, corresponding to ImageNet mean RGB. Blur uses31×31 average pooling. Score decrease is original minus masked malignancy log odds.

Mean high-minus-random decreases are1.067581 (mean fill) and1.320572 (blur fill). Negative per-image changes and perturbation artifacts limit interpretation. This supports relative model influence on development models, not diagnostic correctness or explanation parity on frozen mobile inference.

## 27. Image-quality assessment

`image_quality` converts RGB, resizes with long edge224 without padding, rounds dimensions with Python round and clamps each dimension to at least3, then converts to Pillow grayscale uint8 and Float32. The valid3×3 Laplacian uses kernel [[0,1,0],[1,−4,1],[0,1,0]] with no convolution padding. Sharpness is population variance (`unbiased=False`); darkness fraction uses gray≤10; bright fraction uses gray≥245. Full grayscale resolution is used for exposure fractions, while valid convolution shrinks dimensions by two.

Frozen thresholds are sharpness≥13.274421334266663, dark fraction≤0.0, and bright fraction≤0.025. Equality passes. The quality metric does not verify focus on a lesion or support for a disease class.

## 28. Robustness testing

Synthetic blur, darkness, and overexposure perturbations reduce performance and challenge quality acceptance. Initial quality/confidence rejection produced low coverage; optimized quality comparisons explicitly track malignant misses and unresolved cases. Final threshold search required at least95% validation original and malignant coverage before maximizing corrupted-image rejection. Artificial corruption is limited evidence; natural motion, device ISP differences, cropping, cosmetics, and unusual lesions remain separate conditions.

## 29. OOD experiments

The far-OOD baseline reuses300 CIFAR photographs across fold models. MSP and entropy AUROCs vary substantially; high-confidence OOD inputs remain. These small low-resolution unrelated images cannot validate arbitrary smartphone unsupported-image rejection. No OOD detector is promoted to a reliable gate. Normalized entropy H=−Σ_c p_c log(max(p_c,10^-12))/log6 is a diagnostic, not a guaranteed uncertainty/rejection criterion.

## 30. Full INT8 quantization failure analysis

Static full-graph quantization used representative fold-training calibration inputs. Storage fell approximately68%, but fold1 accuracy fell from0.658879 FP32 to0.110592 INT8 and macro F1 from0.544202 to0.040276 (`edge_evaluation_results.csv`). Optimizing decision thresholds cannot restore collapsed six-class predictions. These artifacts are retained as failed engineering experiments; quantization-node presence alone does not prove acceptable operator execution or accuracy.

## 31. Mixed-precision recovery

Recovery investigated graph preprocessing, optimization modes, per-channel/per-tensor settings, signed/unsigned types, calibration methods, and selective operators. For affine quantization, q=clip(round(x/s)+z,q_min,q_max) and reconstructed x≈s(q−z). Saturation, activation ranges, sensitive nonlinearities, and runtime transformations may produce large errors; exact causal attribution requires further debugging.

Mixed precision retains sensitive operations in floating point and quantizes selected suitable weights/paths. It is not described as a fully integer model. Across folds mean mixed accuracy0.653845 versus FP32 0.653324; mean F1 is0.561436 versus0.564437 (`mixed_cv_summary.csv`). Final selected model has32.2755% storage reduction versus original FP32, a smaller benefit than failed full INT8. Compression changes some predictions; preserve paired error evidence and subtype checks.

## 32. Final model training

The1924-image development set was repartitioned using the first split of five-fold stratified patient grouping with seed42:1538 train,386 validation. MILK clinical initialization provides11-class pretrained features; output is replaced by six PAD classes. Head training and controlled partial fine-tuning save best validation macro F1 across stages. Final checkpoint selects fine_tuning epoch3 with F1 0.5636285447431099. Saved history has12 rows across stages. No new training is authorized by the Android continuation.

## 33. Frozen model export

The original FP32 ONNX graph is6,380,354 bytes, preprocessed FP326,106,378, mixed4,321,063. Input/output contract is fixed. `final_onnx_parity.csv` contains386 validation rows, maximum PyTorch-to-ONNX logit error5.38826×10^-5, processed-to-original error0, and complete top1 agreement. This export check precedes mixed quantization and is not Android parity.

Final mixed validation accuracy0.660622, F1 0.555849, AUROC0.874909, FP32 agreement0.987047. JSON freezes model SHA, preprocessing, quality, decision threshold, and research status. SHA-256 is `6b1e6b5b1bf0fa65f1afbb458393941f00152bdfa55cdf212eece2608f508e50`. Preserve graph and configuration during development.

## 34. Held-out evaluation

`heldout_evaluation_summary.json` records325 test images from196 patients. Classification accuracy0.680000, macro F1 0.512623, balanced accuracy0.513965, malignancy AUROC0.891124, and average precision0.869356. Raw binary TP132/TN130/FP43/FN20 yield sensitivity0.868421 and specificity0.751445.

After quality gating, coverage0.947692 and accepted accuracy0.675325. Of152 malignant images,128 flagged,20 missed,4 unresolved. Of173 other images,42 flagged,118 not flagged,13 unresolved. Complete-system flag rate0.842105 and other false flag rate0.242775 count the original malignant/other denominators. These differ from raw sensitivity and from accepted-only rates.

Class-specific outcomes (`heldout_class_reliability.csv`):

| Class | Images | Correct Classifications | Recall | Flagged | Not Flagged | Unresolved | Flag Rate | Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACK | 104 | 83 | 0.798077 | 34 | 68 | 2 | 0.326923 | 0.980769 |
| BCC | 119 | 94 | 0.789916 | 105 | 10 | 4 | 0.882353 | 0.966387 |
| MEL | 7 | 2 | 0.285714 | 2 | 5 | 0 | 0.285714 | 1.000000 |
| NEV | 35 | 30 | 0.857143 | 2 | 24 | 9 | 0.057143 | 0.742857 |
| SCC | 26 | 0 | 0.000000 | 21 | 5 | 0 | 0.807692 | 1.000000 |
| SEK | 34 | 12 | 0.352941 | 6 | 26 | 2 | 0.176471 | 0.941176 |

No test-driven retuning is permitted. The frozen JSON still contains `held_out_test_completed=false`, a documented stale flag; the later evaluation summary is the evidence of completion. Do not silently rewrite the historical frozen asset.

## 35. Statistical confidence intervals

For each bootstrap iteration, sample196 patient groups with replacement and concatenate every image of the sampled groups, preserving within-patient dependence. Use2000 draws with NumPy seed42; percentile2.5/97.5 estimates form intervals. The F1 statistic is marked NaN when a replicate lacks all six classes (1988 valid replicates), an implementation detail relevant to interpretation.

| Metric | Estimate | Lower 95% CI | Upper 95% CI | Valid Replicates |
| --- | --- | --- | --- | --- |
| Accuracy | 0.680000 | 0.619575 | 0.734763 | 2000 |
| Macro F1 | 0.512623 | 0.420143 | 0.585792 | 1988 |
| AUROC | 0.891124 | 0.850980 | 0.926350 | 2000 |
| Malignant Flag Rate | 0.842105 | 0.770174 | 0.902444 | 2000 |
| Other False Flag Rate | 0.242775 | 0.180393 | 0.308140 | 2000 |
| Coverage | 0.947692 | 0.920731 | 0.971061 | 2000 |

For a binary test, sensitivity=TP/(TP+FN), specificity=TN/(TN+FP), precision=TP/(TP+FP), recall=sensitivity, F1=2PR/(P+R). Macro F1 averages six class F1 values; balanced accuracy averages class recall. AUROC measures positive-score ranking over negatives; average precision summarizes precision at positive recall increments. None is prevalence-independent evidence of clinical utility. Group bootstrap captures uncertainty within this cohort and not geographic transportability.

## 36. Android architecture

The target stack is native Kotlin, Compose/Material3, CameraX, ONNX Runtime Android, coroutines, ViewModel/StateFlow, and Gradle Kotlin DSL. Inspect existing tooling/dependency compatibility before choosing versions. Organize model loading, manifest parsing, preprocessing, quality, postprocessing, attribution, image acquisition, and UI as separate responsibilities. Keep a single reusable CPU session and close native tensors/results deterministically. Read actual engineering status from `ANDROID_ARCHITECTURE.md`; source existence does not prove compilation or device execution.

## 37. On-device inference pipeline

Verify SHA at model load. Decode local image using the frozen orientation contract, reproduce Pillow geometry/interpolation, produce little-endian Float32 NCHW, and invoke input `image`/output `logits`. Stable softmax yields six scores; grouped malignancy uses IDs1/2/4; confidence is maximum score; entropy is normalized by log6. Quality failure takes precedence and yields unresolved. Otherwise S≥0.3902595639228821 yields flagged, else non-exclusionary not flagged. Runtime failures should return an explicit error/unresolved workflow without fabricated scores.

Engineering fixture tolerances begin at logit absolute error0.001 and probability error0.0001, with100% top1 and decision agreement. Do not weaken tolerances to conceal errors. Model-only tensor parity and full image/quality parity are separate tests. Camera inference is unverified until the latter passes.

## 38. Smartphone performance benchmarking

Existing `mixed_benchmark_results.csv` is warmed Mac CPU inference only, approximately1.77–2.35ms means depending on configuration; it excludes image decoding, initialization, quality, UI, and explanation. It cannot predict Redmi latency, battery, or memory. Actual phone runs require warmups and repeated cold/warm timings, mean/median/SD/P95/min/max/count, model/runtime/provider/thread/device details, and image-to-result duration. Memory, thermal, airplane-mode behavior, lifecycle, and repeated inference must also be measured. A sub-second phone objective is a proposed target, not an achievement. See `MOBILE_BENCHMARK.md` for exact pending measurements.

## 39. Privacy and security

Inference must not depend on a server, API account, or Mac connection. Core functionality should need no internet permission and be validated in airplane mode. Avoid cloud analytics or uploads and default image/history retention. Temporary image cleanup, local asset integrity, corrupted input, huge images, and lifecycle resource cleanup need explicit tests. Patient-derived fixtures remain local: tensors are not anonymized. Dataset licenses and clinical privacy require review before any image redistribution. No signing credentials are created or exposed.

## 40. Ethical considerations

False reassurance is a principal risk. The not-flagged state must state that cancer cannot be ruled out and must not delay assessment; flagged state recommends professional assessment without asserting cancer. Quality failures are unresolved rather than benign. Make melanoma/SCC failures visible. Attribution is model influence, not a clinical explanation or tumor boundary. Broad demographic fairness, diagnostic utility, consent workflows, and clinical validation cannot be inferred from a capstone dataset split.

## 41. Research limitations

Five of seven test melanomas were missed; SCC subtype recall was zero. Complete-system sensitivity target was not met. Small minority counts, repeated development selection, dataset acquisition differences, class-conditioned quality coverage, incomplete manual duplicate adjudication, and uncertain broad pretraining overlap limit inference. OOD detection is insufficient. Calibration did not consistently improve results; cross-modal/multitask/distillation gains were absent in key comparisons. Hardware and image preprocessing parity remain engineering requirements. No Indian-population or arbitrary smartphone generalization is established.

## 42. Future work

Complete deployment parity and actual-phone testing first. Any changed preprocessing, new reject rule, different threshold, model, or explanation calibration requires versioned development validation; improved predictive claims need a new independent cohort. Future data work should close source-overlap adjudication, add clinically governed target-population data, improve melanoma and SCC performance, and evaluate natural acquisition variation and rejection bias. Broader model comparisons must preserve patient grouping and report unsuccessful outcomes.

## 43. Conclusion

The evidence supports a compact offline research implementation with measurable storage savings and a reproducible frozen contract. It also reveals severe malignant subtype failures and generalization limits. Engineering success is numerical parity, honest three-state communication, local resource correctness, and observed device functionality. It does not establish suitability for diagnosis. Completed and pending engineering verification are tracked separately from the preserved research results.

## 44. Verified references

Bibliographic metadata was checked against the linked publisher/proceedings/arXiv records on2026-12-08. Entries support methods/data descriptions, not invented novelty or external performance equivalence.

1. Howard, A., Sandler, M., Chu, G., et al. (2019). *Searching for MobileNetV3*. ICCV2019, pp.1314–1324. [arXiv1905.02244](https://arxiv.org/abs/1905.02244).
2. Tan, M., and Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML, PMLR97:6105–6114. [Proceedings](https://proceedings.mlr.press/v97/tan19a.html).
3. Hu, J., Shen, L., and Sun, G. (2018). *Squeeze-and-Excitation Networks*. CVPR, pp.7132–7141. [CVF](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html). Later journal/arXiv versions have additional authors; do not conflate editions.
4. Hinton, G., Vinyals, O., and Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. [arXiv1503.02531](https://arxiv.org/abs/1503.02531).
5. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K.Q. (2017). *On Calibration of Modern Neural Networks*. ICML, PMLR70:1321–1330. [Proceedings](https://proceedings.mlr.press/v70/guo17a.html).
6. Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., and Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV, pp.618–626. [arXiv1610.02391](https://arxiv.org/abs/1610.02391).
7. Jacob, B., Kligys, S., Chen, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR, pp.2704–2713. [arXiv1712.05877](https://arxiv.org/abs/1712.05877).
8. Tschandl, P., Rosendahl, C., and Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. Scientific Data5,180161. [DOI10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).
9. Pacheco, A.G.C., Lima, G.R., Salomão, A.S., et al. (2020). *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones*. Data in Brief32,106221. [PubMed](https://pubmed.ncbi.nlm.nih.gov/32939378/), [DOI10.1016/j.dib.2020.106221](https://doi.org/10.1016/j.dib.2020.106221).
10. International Skin Imaging Collaboration. *MILK10k Benchmark*. Dataset/task/metadata description. [Official challenge page](https://challenge.isic-archive.com/landing/milk10k/). Accessed2026-12-08. This is an official dataset reference; no unverified article author list is supplied.

## 45. Technical appendices

### A. Evidence map

`PROJECT_AUDIT.md` records paths, assets, exact checksums and caveats. `EXPERIMENT_REGISTRY.md` maps experiment families to CSVs. `RESEARCH_FINDINGS.md` contains detailed preserved metrics. `MODEL_CARD.md` records intended use and subgroup failures. `PREPROCESSING_SPECIFICATION.md` and `INFERENCE_PARITY_REPORT.md` are the engineering contract. `TEST_REPORT.md` and `MOBILE_BENCHMARK.md` record observed tests and pending device measurements. `PRIVACY_AND_LIMITATIONS.md` supplies outcome language and retention restrictions.

### B. Existing figures to use without cherry-picking

Include `final_training_curves.png`, `complete_cv_comparison.png`, `reliability_diagram.png`, `occlusion_comparison.png`, `quality_robustness.png`, `optimized_quality_comparison.png`, `quantization_recovery_comparison.png`, `mixed_precision_comparison.png`, `heldout_confusion_matrix.png`, and `heldout_roc_pr_curves.png`. Keep development/test scope in captions. Grad-CAM PNGs must retain actual/predicted/outcome context. Do not publish patient-derived figures before license/privacy review.

### C. Reproducibility guardrails

Use only validation and synthetic images for deployment fixtures. Check the frozen SHA before and after every engineering pipeline. Do not run all notebook cells to restore functions: export/training cells can overwrite evidence. Record software versions, fixture seeds/checksums, execution provider, and numerical differences. A failed parity test remains failed until investigated. No smartphone result is claimed without an observed run on the specified device.

### D. Engineering verification addendum (2026-12-08)

Subsequent implementation produced a native offline Android research application and a 54.103 MB (`54,102,755` bytes) arm64 debug APK, installed on REDMI Note 15 SE 5G / Android 16. The frozen prediction model and all held-out metrics remain unchanged. Eleven Python tests, thirteen Gradle unit tests, and six core phone instrumentation tests pass. All 27 engineering reference images match logits/top-1/quality/decisions; production PNG decoding required ignoring color-description metadata to reproduce Pillow raw samples. Dependency-injected network permissions and telemetry initializer were removed from the merged app. Airplane-mode raw inference passed, and live CameraX capture, temporary capture cleanup, background/foreground state preservation, retake, and Back navigation passed on the physical device after bounding CameraX capture resolution to fit the 256 MB Dalvik heap decoding budget.

Physical CPU 2-thread mean model inference is 15.262 ms over 30 repeats following five warmups; mean RGB-to-result is 92.842 ms and excludes file decoding/UI (a single live CameraX capture measured 86.073 ms model inference and 634.436 ms end-to-end image-to-result). These are fixture-specific engineering measurements, not medical accuracy or universal latency claims. See `MOBILE_BENCHMARK.md` for all distributions and limitations.

Experimental native occlusion exposes a failure: 5/12 maps exceed the unchanged numerical tolerance, despite matching masked-input hashes. Differences approximate one output quantization step. Its UI is disabled; this finding is retained alongside successful core inference parity. This demonstrates why source implementation and attractive heatmaps cannot substitute for runtime verification.
