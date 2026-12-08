#!/usr/bin/env python3
"""Reproduce pure Kotlin RGB-to-tensor and quality parity without Android or training.

Requires a cached Kotlin compiler2.2.21 and JDK17. Config's primitive values are read
from the frozen manifest. A compile-only DeploymentConfig shape stub resolves the
production convenience overload; this test invokes the primitive overload and does
NOT test JSON parsing, Android decoding or ONNX execution. Real assets stay local.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def find_jar(cache, group, artifact, version=None):
    candidates = sorted((cache / group / artifact).rglob("*.jar"))
    candidates = [p for p in candidates if not p.name.endswith(("-sources.jar", "-javadoc.jar"))]
    if version:
        candidates = [p for p in candidates if version in p.parts]
    if not candidates:
        raise SystemExit(f"Missing cached JVM dependency: {group}:{artifact}:{version or 'any'}. Build the Android project to populate Gradle caches first.")
    return str(candidates[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "models/final_deployment/exports/android_parity_v2")
    parser.add_argument("--gradle-cache", type=Path, default=Path.home() / ".gradle/caches/modules-2/files-2.1")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/jvm_preprocessing_parity.json")
    args = parser.parse_args()
    export = ROOT / "models/final_deployment/exports"
    manifest = json.loads((args.fixtures / "manifest.json").read_text())
    config_bytes = (export / "deployment_config.json").read_bytes()
    config = json.loads(config_bytes)
    if hashlib.sha256(config_bytes).hexdigest() != manifest["config_sha256"]:
        raise SystemExit("Frozen deployment config checksum differs from fixture manifest")
    if hashlib.sha256((export / config["model_filename"]).read_bytes()).hexdigest() != manifest["model_sha256"]:
        raise SystemExit("Frozen deployment model checksum differs from fixture manifest")
    pre = config["preprocessing"]
    java_home = os.environ.get("JAVA_HOME")
    java = str(Path(java_home) / "bin/java") if java_home else shutil.which("java")
    if not java:
        raise SystemExit("JDK17 is required; set JAVA_HOME to your JDK17 installation")
    java_version = subprocess.run([java, "-version"], capture_output=True, text=True, check=True).stderr.splitlines()[0]
    cp = ":".join([
        find_jar(args.gradle_cache, "org.jetbrains.kotlin", "kotlin-compiler-embeddable", "2.2.21"),
        find_jar(args.gradle_cache, "org.jetbrains.kotlin", "kotlin-stdlib", "2.2.21"),
        find_jar(args.gradle_cache, "org.jetbrains.kotlin", "kotlin-reflect", "2.2.10"),
        find_jar(args.gradle_cache, "org.jetbrains.kotlin", "kotlin-script-runtime", "2.2.21"),
        find_jar(args.gradle_cache, "org.jetbrains.kotlinx", "kotlinx-coroutines-core-jvm", "1.9.0"),
        find_jar(args.gradle_cache, "org.jetbrains", "annotations", "13.0"),
    ])
    with tempfile.TemporaryDirectory(prefix="dermascan-jvm-parity-") as temp:
        temporary = Path(temp)
        stub = temporary / "DeploymentConfig.kt"
        stub.write_text("""package com.dermascan.edge.domain
class DeploymentConfig(val imageSize:Int,val mean:FloatArray,val std:FloatArray,
 val paddingColor:IntArray,val pixelScale:Float,val minSharpness:Double,
 val maxDarkFraction:Double,val maxBrightFraction:Double)
""")
        rows_file = temporary / "fixtures.tsv"
        rows = []
        for record in manifest["records"]:
            for file_key, hash_key in [("rgb_file", "rgb_sha256"), ("input_file", "input_sha256")]:
                path = args.fixtures / record[file_key]
                if hashlib.sha256(path.read_bytes()).hexdigest() != record[hash_key]:
                    raise SystemExit(f"Fixture checksum mismatch: {path.name}")
            rows.append("\t".join(map(str, [record["id"], record["width"], record["height"],
                (args.fixtures / record["rgb_file"]).resolve(), (args.fixtures / record["input_file"]).resolve()])))
        rows_file.write_text("\n".join(rows))
        kotlin_root = ROOT / "android/app/src/main/java/com/dermascan/edge"
        output = temporary / "parity.jar"
        sources = [stub, kotlin_root / "domain/ResearchResult.kt",
            kotlin_root / "preprocessing/FrozenPreprocessing.kt", kotlin_root / "quality/FrozenQuality.kt",
            ROOT / "scripts/jvm/PreprocessingParityHarness.kt"]
        subprocess.run([java, "-cp", cp, "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler", "-no-stdlib", "-no-reflect",
                        "-classpath", cp, "-d", str(output), *map(str, sources)], check=True, cwd=ROOT)
        process = subprocess.run([java, "-cp", f"{output}:{cp}", "PreprocessingParityHarnessKt", str(rows_file),
            str(pre["size"]), ",".join(map(str, pre["mean"])), ",".join(map(str, pre["std"])),
            ",".join(map(str, pre["padding_color"])), str(pre["pixel_scale"])],
            check=True, capture_output=True, text=True, cwd=ROOT)
    by_id = {r["id"]: r for r in manifest["records"]}
    differences = []
    for line in process.stdout.splitlines():
        name, tensor, count, sharpness, brightness, dark, bright = line.split("\t")
        expected = by_id[name]["quality"]
        differences.append({"id": name, "max_tensor_error": float(tensor), "tensor_differing_elements": int(count),
            "sharpness_abs_error": abs(float(sharpness) - expected["Sharpness"]),
            "brightness_abs_error": abs(float(brightness) - expected["Brightness"]),
            "dark_fraction_abs_error": abs(float(dark) - expected["Dark Fraction"]),
            "bright_fraction_abs_error": abs(float(bright) - expected["Bright Fraction"])})
    if len(differences) != len(by_id):
        raise SystemExit("Missing JVM fixture results")
    report = {"runtime": "JVM, Kotlin compiler2.2.21", "java_version": java_version, "scope": "raw RGB primitive preprocessing overload and quality; compile-only config shape stub; no Android decode, JSON parse or ONNX inference",
        "fixture_count": len(differences), "model_sha256": manifest["model_sha256"], "config_sha256": manifest["config_sha256"],
        "max_tensor_error": max(r["max_tensor_error"] for r in differences),
        "max_sharpness_error": max(r["sharpness_abs_error"] for r in differences),
        "max_brightness_error": max(r["brightness_abs_error"] for r in differences),
        "max_dark_fraction_error": max(r["dark_fraction_abs_error"] for r in differences),
        "max_bright_fraction_error": max(r["bright_fraction_abs_error"] for r in differences), "records": differences}
    report["passed"] = all(report[key] == 0.0 for key in ["max_tensor_error", "max_sharpness_error", "max_brightness_error", "max_dark_fraction_error", "max_bright_fraction_error"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    if not report["passed"]:
        raise SystemExit("JVM preprocessing/quality parity mismatch; investigate without loosening criteria")


if __name__ == "__main__":
    main()
