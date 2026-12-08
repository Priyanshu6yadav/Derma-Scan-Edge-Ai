#!/usr/bin/env python3
"""Measure experimental attribution on the 12 private development reference tensors."""
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from dermascan_edge.reference import load_config, create_session, onnx_predict, sha256
from dermascan_edge.attribution import occlusion, deletion_comparison

config, model = load_config(ROOT)
folder = model.parent / "android_parity_v2"
manifest = json.loads((folder / "manifest.json").read_text())
output = folder / "occlusion_reference.json"
if output.exists():
    raise FileExistsError("Refusing to overwrite previous attribution evidence")
session = create_session(model)
predict = lambda x: onnx_predict(session, x)
records = []
for row in manifest["records"]:
    if row["category"] != "development_validation":
        continue
    tensor = np.fromfile(folder / row["input_file"], dtype="<f4").reshape(1, 3, 224, 224)
    start = time.perf_counter()
    attr = occlusion(predict, tensor, config)
    elapsed = (time.perf_counter() - start) * 1000
    faithfulness = deletion_comparison(predict, tensor, config, attr)
    records.append({"id": row["id"], "label": row["label"], "target_class_id": attr["target_class_id"],
                    "target_score": attr["target_score"], "signed_score_drops": attr["signed_score_drops"].tolist(),
                    "host_reference_latency_ms": elapsed, **faithfulness})
result = {"method": "constant-gray occlusion sensitivity", "grid": 7,
          "model_sha256": sha256(model), "runtime": manifest["versions"]["onnxruntime"],
          "execution_provider": "CPUExecutionProvider", "records": records,
          "high_exceeds_random_count": sum(r["high_exceeds_random"] for r in records),
          "high_exceeds_low_count": sum(r["high_exceeds_low"] for r in records),
          "limitations": ["12 selected development images, no statistical validation or external generalization.",
                          "Host timings are not smartphone benchmark results.",
                          "Attribution is not clinical explanation or lesion segmentation.",
                          "Occlusion changes input distribution; no clinical safety inference."]}
output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(f"Attribution: {len(records)} fixtures; high > random {result['high_exceeds_random_count']}; high > low {result['high_exceeds_low_count']}")
print("Saved private reference:", output.relative_to(ROOT))
