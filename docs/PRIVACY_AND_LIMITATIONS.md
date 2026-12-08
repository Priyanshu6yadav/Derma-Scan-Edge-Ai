# Privacy, use limits, and research communication

The research application is intended to run inference on a phone without a backend. Source-code intent alone does not prove no network traffic: Android manifest inspection and airplane-mode/device tests are necessary and must be reported in `TEST_REPORT.md`. No cloud upload, analytics, account, advertisement, or subscription is required for the requested core workflow. Model checksum verification protects artifact identity, not clinical validity.

Do not retain patient images by default. If optional history is implemented, it must be explicit opt-in, local, deletable, and excluded from automatic backup where feasible. Camera/gallery files should be held only for the current user-directed workflow; temporary storage needs lifecycle cleanup. Document actual application retention behavior rather than assuming it from this policy.

Dataset photographs and fixture tensors are patient-derived artifacts. Tensor normalization does not anonymize source content. Keep real-image parity fixtures local; do not commit, publish, or package them into a redistributable APK without provenance, license, and privacy review. Dataset-level metadata includes attribution/license fields that may vary per record; an example MILK record declares CC-BY-NC. No blanket redistribution authorization was verified. Public fixture bundles should use synthetic images and engineering metadata without patient paths.

## Required outcome language

- **Flagged:** “The research model flagged this image. Seek professional assessment. This is not a diagnosis.”
- **Not flagged:** “The research model did not flag this image. Skin cancer cannot be ruled out. Do not use this result to delay medical assessment.”
- **Unresolved:** “The system could not provide a usable research assessment. Retake the image or seek professional assessment.”

Do not describe a not-flagged result as safe, cancer-free, confirmed benign, or no doctor needed. Avoid presenting softmax percentages as a person's actual risk. Quality acceptance does not establish supported lesion content, and a framing guide is not a detector. Attribution overlays show influences on outputs, not lesion boundaries or cancer locations.

## Evidence limitations

Held-out melanoma performance was 2/7 flagged; SCC subtype accuracy was 0/26, although 21/26 were grouped-malignancy flagged. Overall malignant flagging was 128/152, below the 90% target. Four malignant cases were unresolved and must stay in cohort accounting. The quality gate accepted only 26/35 NEV images, illustrating differential coverage. Broader demographic/device generalization, Indian-population performance, unsupported-image recognition, clinical utility, and clinical validation remain unestablished.

All 186 original near-duplicate decisions remain manually unreviewed even though complete implicated development groups were conservatively quarantined. Metadata/identifier non-overlap cannot establish that every pretraining image is unrelated. Preserve this uncertainty in reports.

The test cohort has already been inspected; it must never be reused to tune thresholds, preprocessing, model weights, explanation settings, or reject rules. New predictive improvements require a new independent cohort. Engineering parity tests should use development and synthetic fixtures, not held-out patient images.
