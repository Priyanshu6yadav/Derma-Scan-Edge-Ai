# Frozen deployment preprocessing specification

Derived on 2026-12-08 from `notebooks/04_baseline_training.ipynb` cells 10, 11, 440 and 491 (zero-based), frozen `deployment_config.json`, and installed Pillow 13.0.0. The old Phase 31.1 manifest records the original helper source. `src/dermascan_edge/reference.py` is executable independently of notebook state. Reference tests compare it to the notebook and previous fixtures.

## Decode and orientation

`load_edge_input` uses `Image.open(path).convert("RGB")`. **No EXIF transpose, color-profile conversion, cropping, segmentation, detection, white balance, or skin filtering occurs.** Palette/grayscale inputs use Pillow RGB conversion. Alpha is discarded by RGB conversion; it is not composited onto a white background. For animated files Pillow's first frame is used; unsupported Android decoding formats must fail explicitly rather than silently substitute pixels.

The training `SkinLesionDataset` applies `ImageOps.exif_transpose`. This differs from the frozen ONNX validation/test pipeline. Do not silently resolve this inconsistency in deployment. A synthetic orientation-6 JPEG preserves untransposed reference pixels. A future orientation-corrected pipeline requires its own version and independent evaluation. JPEG decoders may differ across platforms; raw RGB and PNG preprocessing tests do not prove arbitrary JPEG byte-to-pixel parity.

## Classifier image preparation

1. Apply `ImageOps.pad(image, (224,224), BILINEAR, color=(128,128,128))` with default centering `(0.5,0.5)`.
2. Pillow `contain` compares original aspect ratio against 1. Landscape: width 224, height `round(h/w*224)`; portrait: height 224, width `round(w/h*224)`; square: 224 by 224. Python `round` is nearest with ties to even. It does not use ceiling or Android's default `roundToInt`.
3. Bilinear resizing uses Pillow's separable convolution with widened filter support for downsampling (antialias), normalized coefficients and fixed-point integer RGB intermediate results. Android `Bitmap.createScaledBitmap` is not presumed equivalent. Exact edge coefficient normalization and per-pass rounding matter. Extreme aspect ratios that round a dimension to zero are an existing edge case, not permission to silently change the reference.
4. Paste into gray square. Offset along padded axis is `round((224-resized_dimension)*0.5)`, again ties to even. Unpadded axis starts at zero. Padding participates in classifier normalization.
5. Torchvision `ToTensor`: unsigned RGB pixels to Float32, divide by 255.0, channels first. For channel c: `x[c,y,x] = (pixel/255 - mean[c]) / std[c]`, with Float32 arithmetic. Mean `[0.485,0.456,0.406]`; std `[0.229,0.224,0.225]`.
6. Add batch axis: contiguous Float32 `[1,3,224,224]`, RGB/NCHW. Binary fixtures are explicitly little endian, 602,112 bytes each. Input name `image`, output name `logits`, output `[1,6]`.

## Image-quality algorithm

Quality is measured on the original decoded RGB image, not the gray-padded classifier tensor.

1. Scale factor `s=224/max(width,height)`; resize to `(max(3,round(width*s)), max(3,round(height*s)))` using Pillow BILINEAR. Upscaling is permitted. No padding is added.
2. Convert resized RGB to 8-bit Pillow `L`, then Float32. Pillow's integer luminance conversion uses coefficients corresponding to 0.299 R + 0.587 G + 0.114 B with integer rounding. Android grayscale conversion must match the actual implementation, not approximate with a different color-space transform.
3. Apply a valid/no-padding, stride-1 2D convolution with `[[0,1,0],[1,-4,1],[0,1,0]]`. No reflected, replicated or zero-padded border samples. Result dimensions `(height-2,width-2)`.
4. Sharpness is population variance, `torch.var(unbiased=False)`, of those Float32 Laplacian values. Brightness is NumPy Float32 grayscale mean converted to Python float.
5. Dark fraction: count `gray <= 10` divided by total grayscale pixels. Bright fraction: count `gray >= 245` divided by total grayscale pixels. Both intensity comparisons are inclusive.

Frozen gate is enabled. Accept if **all**: sharpness >= 13.274421334266663; dark fraction <= 0.0; bright fraction <= 0.025. Read exact values from the manifest. A single dark pixel fails the current gate. No threshold is retuned here. Quality acceptance does not establish supported image content.

## Postprocessing and outcomes

Class order: ACK, BCC, MEL, NEV, SCC, SEK. Temperature 1.0. Stable softmax is `exp(z-max(z))/sum(exp(z-max(z)))`; no sigmoid per class. Malignancy score is `p[1]+p[2]+p[4]`. Confidence is max softmax. Normalized entropy is `-sum(p*log(clip(p,1e-12,1)))/log(6)`, matching the existing engineering fixtures. These scores are not established probabilities of a patient's condition.

Quality failure takes precedence: **Unresolved**. Otherwise score >= 0.3902595639228821 yields **Flagged**; smaller score yields **Not Flagged**. Confidence rejection is disabled. No validated OOD rejection is available. The unsupported document fixture tests reproducibility, not successful rejection of non-skin images. Invalid/nonfinite computational inputs must produce an explicit error/unresolved state, never a reassuring result.

## Fixture scope and tolerances

`scripts/generate_parity_fixtures.py` samples two images per class from `results/final_validation_split.csv` with seed 42. The separate `android_parity_v2` directory preserves original evidence. It adds portrait, landscape, odd size, 1×1/2×3, blur, darkness, overexposure, uniform, intensity-boundary and EXIF/non-skin fixtures. Six isolated postprocessing cases test inclusive threshold boundaries; they are not fabricated image logits.

Android acceptance requires absolute logit error <=0.001, probability error <=0.0001, 100% fixture top-1 and outcome agreement. Record errors and runtime/provider; do not widen tolerances to hide failures. Float32 quality reductions may differ by a few ULP across runtimes; measure that difference and separately require identical gate decisions, especially on boundary cases. Passing tensor inference alone is not image-to-result parity. Camera encoding and EXIF behavior require separate physical-device tests.

## Deterministic Kotlin port details

The port follows Pillow13 resampling, not generic bilinear interpolation: triangular filter support is `max(1,input/output)`, centers `(i+0.5)*scale`, edge-clipped coefficients renormalized and rounded into22-bit fixed-point coefficients; uint8 convolution uses bias2^21 and shifts22 bits each pass. Pillow13 resizes vertically first only when `(inputHeight-outputHeight)>0` and greater than `2*(inputWidth-outputWidth)`; otherwise it resizes horizontally first. Per-pass integer rounding means pass order matters. Luminance is `(19595*R+38470*G+7471*B+32768)>>16`. See [Pillow13 Resample.c](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Resample.c) and [Convert.c](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Convert.c). Notices are retained in `android/THIRD_PARTY_NOTICES.md`.

Kotlin raw-RGB tensor and quality parity was exactly0.0 error across all 27 private fixtures on the host JVM. This finite fixture result does not guarantee identical Float32 reductions for every possible input or identical decoding on Android.

## Android PNG decode parity correction

Pillow's frozen RGB path ignores embedded ICC/gamma color-management metadata. Android's decoder/getPixels otherwise applies the tagged color space. For PNG inputs only, `FrozenImageBytes.ignorePngColorMetadata` removes iCCP,gAMA,cHRM,sRGB,cICP,mDCv,cLLi chunks before decoding; critical chunks and compressed IDAT bytes are retained. This reproduces frozen raw RGB samples instead of silently color-converting them. Production ContentResolver decoding then passed all 12 actual development PNGs and15 synthetic cases on the phone. Inputs are bounded to32MiB encoded data and a device-memory-dependent pixel budget up to24 megapixels; exceeding this returns an explicit error rather than resizing differently. Unverified non-PNG wide-gamut or transparent inputs are rejected.
