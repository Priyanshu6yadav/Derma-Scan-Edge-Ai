#!/usr/bin/env python3
"""Extend private instrumentation assets with byte-identical validation source files.

Only the selected twelve development-validation images are copied; never the held-out
cohort. Existing manifest/tensors and all frozen assets remain untouched.
"""
import json
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermascan_edge.reference import load_config, sha256

config, model = load_config(ROOT)
folder = model.parent / "android_parity_v2"
manifest = json.loads((folder / "manifest.json").read_text())
records = []
for row in manifest["records"]:
    source = ROOT / row["source_image"]
    if sha256(source) != row["source_sha256"]:
        raise ValueError(f"Source image changed for {row['id']}")
    if row["category"] == "development_validation":
        target = folder / (row["id"] + "_source" + source.suffix)
        if target.exists() and sha256(target) != row["source_sha256"]:
            raise ValueError(f"Refusing to replace differing encoded fixture: {target.name}")
        if not target.exists():
            shutil.copy2(source, target)
    else:
        target = source
    records.append({"id": row["id"], "encoded_file": target.name, "sha256": sha256(target)})
content = json.dumps({"purpose": "Private local development sources; not for redistribution.",
    "model_sha256": config["sha256"], "records": records}, indent=2) + "\n"
index = folder / "encoded_sources.json"
if index.exists() and index.read_text() != content:
    raise ValueError("Refusing to replace different encoded source index")
index.write_text(content)
print("Staged 12 local validation source files and index for all 27 encoded image tests.")
