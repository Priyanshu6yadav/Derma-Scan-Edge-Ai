"""Literal deployment semantics extracted from notebook cells 10, 11, 440, 491.

Intentionally does not apply EXIF orientation. Changing this requires a versioned
experiment; the held-out deployment was evaluated with untransposed pixels.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy.special import softmax
from torchvision import transforms

FROZEN_SHA256 = "6b1e6b5b1bf0fa65f1afbb458393941f00152bdfa55cdf212eece2608f508e50"
FROZEN_CONFIG_SHA256 = "9fefed5228159e1c9a5469a1f21604d90ef97da65907ae41d67aa4498917d9a1"
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(root: Path) -> tuple[dict, Path]:
    folder = root / "models/final_deployment/exports"
    if sha256(folder / "deployment_config.json") != FROZEN_CONFIG_SHA256:
        raise ValueError("Frozen configuration checksum mismatch")
    config = json.loads((folder / "deployment_config.json").read_text())
    model = folder / config["model_filename"]
    if config["sha256"] != FROZEN_SHA256 or sha256(model) != FROZEN_SHA256:
        raise ValueError("Frozen mixed model checksum mismatch")
    if (config["class_names"] != CLASSES or config["malignant_class_ids"] != [1, 2, 4]
            or config["input_shape"] != [1, 3, 224, 224]
            or config["input_dtype"] != "float32" or not config["research_only"]):
        raise ValueError("Unsupported frozen deployment contract")
    return config, model


class ResizeWithPadding:
    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        return ImageOps.pad(image, (self.size, self.size),
                            method=Image.Resampling.BILINEAR, color=(128, 128, 128))


def preprocess(image: Image.Image, config: dict) -> np.ndarray:
    prep = config["preprocessing"]
    transform = transforms.Compose([
        ResizeWithPadding(prep["size"]), transforms.ToTensor(),
        transforms.Normalize(prep["mean"], prep["std"]),
    ])
    tensor = transform(image.convert("RGB"))
    return np.ascontiguousarray(tensor.unsqueeze(0).numpy(), dtype="<f4")


def load_edge_input(path: Path, config: dict) -> np.ndarray:
    with Image.open(path) as source:
        return preprocess(source, config)


def image_quality(image: Image.Image) -> dict:
    image = image.convert("RGB")
    w, h = image.size
    scale = 224 / max(w, h)
    resized = image.resize((max(3, round(w * scale)), max(3, round(h * scale))),
                           Image.Resampling.BILINEAR)
    gray = np.asarray(resized.convert("L"), dtype=np.float32)
    tensor = torch.from_numpy(gray)[None, None]
    kernel = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])[None, None]
    laplacian = F.conv2d(tensor, kernel)
    return {"Sharpness": laplacian.var(unbiased=False).item(),
            "Brightness": float(gray.mean()),
            "Dark Fraction": float((gray <= 10).mean()),
            "Bright Fraction": float((gray >= 245).mean())}


def quality_decision(quality: dict, config: dict) -> tuple[bool, list[str]]:
    gate = config["quality_gate"]
    if not gate["enabled"]:
        return True, []
    failures = []
    for key, limit, condition, reason in [
        ("Sharpness", "min_sharpness", lambda x, y: x >= y, "Low sharpness"),
        ("Dark Fraction", "max_dark_fraction", lambda x, y: x <= y, "Dark pixels"),
        ("Bright Fraction", "max_bright_fraction", lambda x, y: x <= y, "Bright pixels"),
    ]:
        value = quality[key]
        if not np.isfinite(value) or not condition(value, gate[limit]):
            failures.append(reason)
    return not failures, failures


def research_outcome(score: float, quality: dict, config: dict) -> str:
    passed, _ = quality_decision(quality, config)
    if not passed or not np.isfinite(score):
        return "Unresolved"
    return "Flagged" if score >= config["decision"]["malignancy_threshold"] else "Not Flagged"


def postprocess(logits: np.ndarray, quality: dict, config: dict) -> dict:
    values = np.asarray(logits, dtype=np.float32).reshape(-1)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("Expected six finite logits")
    probabilities = softmax(values / config["decision"]["temperature"])
    score = float(probabilities[config["malignant_class_ids"]].sum())
    passed, reasons = quality_decision(quality, config)
    return {
        "logits": values.tolist(), "probabilities": probabilities.tolist(),
        "predicted_class": config["class_names"][int(probabilities.argmax())],
        "confidence": float(probabilities.max()),
        "normalized_entropy": float(-np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1))) / np.log(6)),
        "malignancy_score": score, "quality": quality,
        "quality_passed": passed, "quality_reasons": reasons,
        "outcome": research_outcome(score, quality, config),
    }


def create_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def onnx_predict(session: ort.InferenceSession, tensor: np.ndarray) -> np.ndarray:
    if tensor.shape != (1, 3, 224, 224) or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
        raise ValueError("Expected finite float32 NCHW [1,3,224,224]")
    return session.run(["logits"], {"image": tensor})[0]
