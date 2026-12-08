#!/usr/bin/env python3
"""Diagnose attribution parity using checksummed worst-cell inputs, not relaxed tolerances."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from dermascan_edge.reference import load_config, create_session, onnx_predict

config, model = load_config(ROOT)
folder = model.parent / "android_parity_v2"
manifest = json.loads((folder / "manifest.json").read_text())
records = {r["id"]: r for r in manifest["records"]}
phone = json.loads((ROOT / "reports/android_occlusion_report.json").read_text())
session = create_session(model)
prep = config["preprocessing"]
fill = (np.asarray(prep["padding_color"], np.float32) / np.float32(prep["pixel_scale"])
        - np.asarray(prep["mean"], np.float32)) / np.asarray(prep["std"], np.float32)
comparisons = []
for row in phone["records"]:
    if "masked_input_sha256" not in row:
        raise RuntimeError("Full diagnostic phone report required; initial short report is insufficient")
    fixture = records[row["id"]]
    tensor = np.fromfile(folder / fixture["input_file"], dtype="<f4").reshape(1, 3, 224, 224)
    y, x = divmod(row["worst_cell"], 7)
    tensor[0, :, y*32:(y+1)*32, x*32:(x+1)*32] = fill[:, None, None]
    local_hash = hashlib.sha256(tensor.tobytes()).hexdigest()
    logits = onnx_predict(session, tensor)[0]
    comparisons.append({"id": row["id"], "worst_cell": row["worst_cell"],
        "masked_tensor_sha256_matches": local_hash == row["masked_input_sha256"],
        "gray_fill_bits_match": fill.view(np.int32).tolist() == row["gray_fill_float_bits"],
        "host_masked_logits": logits.tolist(), "phone_masked_logits": row["masked_logits"],
        "masked_logit_max_abs_error": float(np.max(np.abs(logits - row["masked_logits"]))),
        "signed_score_max_abs_error": row["max_signed_score_error"]})
report = {"purpose": "Attribute failed parity to input bytes vs runtime behavior without changing frozen model.",
    "records": comparisons, "all_masked_tensors_equal": all(r["masked_tensor_sha256_matches"] for r in comparisons),
    "max_masked_logit_error": max(r["masked_logit_max_abs_error"] for r in comparisons),
    "max_signed_score_error": max(r["signed_score_max_abs_error"] for r in comparisons),
    "conclusion": "Read per-case evidence. Matching input bytes with different logits isolates runtime execution, not preprocessing; exact operator-level cause requires further investigation."}
(ROOT / "reports/occlusion_diagnostic_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k:v for k,v in report.items() if k != "records"}, indent=2))
