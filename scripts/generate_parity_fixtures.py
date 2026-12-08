#!/usr/bin/env python3
"""Generate private development-only parity fixtures without modifying old evidence."""
from __future__ import annotations
import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import PIL
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from dermascan_edge.reference import (load_config, sha256, preprocess, image_quality,
    create_session, onnx_predict, postprocess, research_outcome)


def pattern(width, height):
    yy, xx = np.indices((height, width))
    return Image.fromarray(np.stack([(xx * 11 + yy * 3) % 256,
        (xx * 2 + yy * 7) % 256, (xx * 5 + yy * 13) % 256], axis=-1).astype(np.uint8))


def synthetic_cases():
    yield "portrait", pattern(127, 311)
    yield "landscape", pattern(319, 133)
    yield "odd_dimensions", pattern(225, 227)
    yield "tiny_1x1", Image.new("RGB", (1, 1), (128, 128, 128))
    yield "tiny_2x3", pattern(2, 3)
    yield "blur", pattern(237, 201).filter(ImageFilter.GaussianBlur(12))
    yield "darkness", Image.new("RGB", (257, 199), (5, 5, 5))
    yield "overexposure", Image.new("RGB", (257, 199), (250, 250, 250))
    yield "uniform", Image.new("RGB", (257, 199), (128, 128, 128))
    for level in [10, 11, 244, 245]:
        yield f"intensity_{level}", Image.new("RGB", (224, 224), (level,) * 3)
    # Non-skin input is intentionally NOT automatically rejected by a validated OOD detector.
    image = Image.new("RGB", (301, 213), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 280, 190), outline="black", width=5)
    draw.text((32, 90), "UNSUPPORTED NON-SKIN INPUT", fill="navy")
    yield "unsupported_document", image
    yield "exif_rotation_6", pattern(151, 237)


def original_helpers():
    notebook = json.loads((ROOT / "notebooks/04_baseline_training.ipynb").read_text())
    names = {"ResizeWithPadding", "load_edge_input", "image_quality", "create_session", "onnx_predict"}
    definitions = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                # The first definition is the original; later recovery cells may duplicate it.
                definitions.setdefault(node.name, ast.get_source_segment(source, node))
    if set(definitions) != names:
        raise RuntimeError("Original notebook helper definitions missing")
    return definitions


def generate(output: Path):
    config, model = load_config(ROOT)
    onnx.checker.check_model(str(model))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing evidence: {output}. Choose --output another directory.")
    final_val = pd.read_csv(ROOT / "results/final_validation_split.csv")
    # Development validation only. No held-out images or test predictions are read.
    if len(final_val) != config["validation"]["validation_images"]:
        raise ValueError("Final validation metadata size differs from frozen configuration")
    reference = pd.concat([final_val.loc[final_val.label.eq(i)].sample(n=2, random_state=42)
                           for i in range(6)], ignore_index=True)
    output.mkdir(parents=True)
    session = create_session(model)
    if [(x.name, x.shape, x.type) for x in session.get_inputs()] != [("image", [1, 3, 224, 224], "tensor(float)")]:
        raise ValueError("Unexpected ONNX input contract")
    records = []

    def save_record(identifier, path, category, label=None):
        with Image.open(path) as source:
            image = source.convert("RGB")  # Deliberately no EXIF transpose.
        tensor = preprocess(image, config)
        tensor_name, rgb_name = f"{identifier}_input.f32", f"{identifier}.rgb"
        tensor.tofile(output / tensor_name)
        np.asarray(image, dtype=np.uint8).tofile(output / rgb_name)
        logits = onnx_predict(session, tensor)[0]
        records.append({"id": identifier, "category": category, "label": label,
            "class_name": config["class_names"][label] if label is not None else None,
            "source_image": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
            "source_sha256": sha256(path), "width": image.width, "height": image.height,
            "rgb_file": rgb_name, "rgb_sha256": sha256(output / rgb_name),
            "input_file": tensor_name, "input_sha256": sha256(output / tensor_name),
            "input_shape": list(tensor.shape), "input_dtype": "little-endian float32", "input_layout": "NCHW",
            **postprocess(logits, image_quality(image), config)})

    for index, row in reference.iterrows():
        save_record(f"reference_{index:02d}", Path(row.image_path), "development_validation", int(row.label))
    for name, image in synthetic_cases():
        filename = output / (name + (".jpg" if name == "exif_rotation_6" else ".png"))
        if name == "exif_rotation_6":
            exif = Image.Exif()
            exif[274] = 6
            image.save(filename, quality=95, exif=exif)
        else:
            image.save(filename)
        save_record(name, filename, "synthetic")

    gate = config["quality_gate"]
    quality = {"Sharpness": gate["min_sharpness"], "Brightness": 128.,
               "Dark Fraction": gate["max_dark_fraction"], "Bright Fraction": gate["max_bright_fraction"]}
    threshold = config["decision"]["malignancy_threshold"]
    decisions = []
    for name, q, score in [
        ("all_equal_inclusive", quality, threshold),
        ("score_below", quality, float(np.nextafter(threshold, -np.inf))),
        ("score_above", quality, float(np.nextafter(threshold, np.inf))),
        ("sharpness_below", {**quality, "Sharpness": float(np.nextafter(gate["min_sharpness"], -np.inf))}, threshold),
        ("dark_above", {**quality, "Dark Fraction": float(np.nextafter(gate["max_dark_fraction"], np.inf))}, threshold),
        ("bright_above", {**quality, "Bright Fraction": float(np.nextafter(gate["max_bright_fraction"], np.inf))}, threshold),
    ]:
        decisions.append({"id": name, "quality": q, "malignancy_score": score,
                          "outcome": research_outcome(score, q, config)})
    manifest = {"schema_version": 2, "purpose": "Local private development fixtures; no held-out data; not clinical validation.",
        "seed": 42, "model_sha256": sha256(model),
        "config_sha256": sha256(model.parent / "deployment_config.json"),
        "versions": {"numpy": np.__version__, "pillow": PIL.__version__, "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "onnxruntime": ort.__version__},
        "execution_provider": "CPUExecutionProvider", "intra_op_threads": 2, "inter_op_threads": 1,
        "tolerances": {"max_abs_logit_error": .001, "max_abs_probability_error": .0001,
                       "top1_agreement": 1., "decision_agreement": 1.},
        "preprocessing_sources": original_helpers(), "records": records, "decision_cases": decisions,
        "limitations": ["EXIF orientation ignored to preserve frozen deployment.",
                        "Unsupported non-skin fixture is not a validated OOD rejection test.",
                        "Threshold boundary cases are postprocessing fixtures, not fabricated model logits."]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    if sha256(model) != config["sha256"]:
        raise RuntimeError("Frozen model changed during fixture generation")
    print(f"Generated {len(records)} image fixtures and {len(decisions)} decision cases at {output.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models/final_deployment/exports/android_parity_v2")
    args = parser.parse_args()
    generate(args.output.resolve())
