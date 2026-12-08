"""Experimental gradient-free occlusion on frozen normalized classifier tensors.

These are model-attribution scores, not lesion segmentation or clinical evidence.
"""
import numpy as np
from scipy.special import softmax


def occlusion(predict, tensor, config, target=None, grid=7):
    size = config["preprocessing"]["size"]
    if tensor.shape != (1, 3, size, size) or grid < 1 or size % grid:
        raise ValueError("Occlusion requires a divisible grid and the frozen NCHW tensor")
    temperature = config["decision"]["temperature"]
    initial = softmax(predict(tensor)[0] / temperature)
    target = int(initial.argmax()) if target is None else target
    if not 0 <= target < len(initial):
        raise ValueError("Invalid attribution target class")
    prep = config["preprocessing"]
    fill = (np.asarray(prep["padding_color"], np.float32) / np.float32(prep["pixel_scale"])
            - np.asarray(prep["mean"], np.float32)) / np.asarray(prep["std"], np.float32)
    patch = size // grid
    changes = np.zeros((grid, grid), dtype=np.float32)
    for row in range(grid):
        for col in range(grid):
            modified = tensor.copy()
            modified[0, :, row*patch:(row+1)*patch, col*patch:(col+1)*patch] = fill[:, None, None]
            value = softmax(predict(modified)[0] / temperature)[target]
            changes[row, col] = initial[target] - value
    return {"method": "constant-gray occlusion sensitivity", "grid": grid,
            "target_class_id": target, "target_score": float(initial[target]),
            "signed_score_drops": changes, "replacement": fill}


def deletion_comparison(predict, tensor, config, attribution, seed=42, fraction=.2):
    """Equal-area top/low/random deletion; negative drops remain negative."""
    values = attribution["signed_score_drops"].ravel()
    count = max(1, round(len(values) * fraction))
    ranking = np.argsort(values, kind="stable")
    selections = {"high": ranking[-count:], "low": ranking[:count],
                  "random": np.random.default_rng(seed).choice(len(values), count, replace=False)}
    grid = attribution["grid"]
    patch = config["preprocessing"]["size"] // grid
    drops = {}
    for name, selection in selections.items():
        modified = tensor.copy()
        for index in selection:
            row, col = divmod(int(index), grid)
            modified[0, :, row*patch:(row+1)*patch, col*patch:(col+1)*patch] = attribution["replacement"][:, None, None]
        value = softmax(predict(modified)[0] / config["decision"]["temperature"])[attribution["target_class_id"]]
        drops[name] = attribution["target_score"] - float(value)
    return {"deleted_cells": count, "fraction": count / len(values), "score_drops": drops,
            "high_exceeds_random": drops["high"] > drops["random"],
            "high_exceeds_low": drops["high"] > drops["low"]}
