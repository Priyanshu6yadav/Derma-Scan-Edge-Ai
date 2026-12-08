#!/usr/bin/env python3
"""Stage verified local model/config; never bundle patient parity fixtures in the app."""
import argparse
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermascan_edge.reference import load_config, sha256

def stage():
    config, model = load_config(ROOT)
    destination = ROOT / "android/app/src/main/assets"
    destination.mkdir(parents=True, exist_ok=True)
    for source in [model, model.parent / "deployment_config.json"]:
        target = destination / source.name
        if target.exists() and sha256(target) != sha256(source):
            raise ValueError(f"Refusing to replace a different asset: {target}")
        if not target.exists():
            shutil.copy2(source, target)
    notices = ROOT / "android/THIRD_PARTY_NOTICES.md"
    if notices.is_file():
        shutil.copy2(notices, destination / "THIRD_PARTY_NOTICES.txt")
    assert sha256(destination / model.name) == config["sha256"]
    print("Staged checksum-verified model and frozen config only. No patient images or tensors included.")

if __name__ == "__main__":
    stage()
