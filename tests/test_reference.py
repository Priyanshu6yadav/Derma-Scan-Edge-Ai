"""Regression tests against the frozen notebook and local development fixtures."""
import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from dermascan_edge import reference as ref


class FrozenReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.model = ref.load_config(ROOT)
        cls.folder = cls.model.parent / "android_parity_v2"
        cls.manifest = json.loads((cls.folder / "manifest.json").read_text())
        cls.session = ref.create_session(cls.model)

    def test_model_integrity_and_contract(self):
        import onnx
        onnx.checker.check_model(str(self.model))
        self.assertEqual(ref.sha256(self.model), self.manifest["model_sha256"])
        self.assertEqual(self.session.get_inputs()[0].shape, [1, 3, 224, 224])
        self.assertEqual(self.session.get_outputs()[0].shape, [1, 6])
        self.assertEqual(self.session.get_providers(), ["CPUExecutionProvider"])

    def test_reference_matches_original_notebook_preprocessing_and_quality(self):
        namespace = {"Image": Image, "ImageOps": ImageOps, "torch": torch,
                     "F": F, "np": np}
        for name in ["ResizeWithPadding", "image_quality"]:
            exec(self.manifest["preprocessing_sources"][name], namespace)
        transform = transforms.Compose([namespace["ResizeWithPadding"](224),
            transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        for row in self.manifest["records"]:
            with self.subTest(fixture=row["id"]):
                with Image.open(ROOT / row["source_image"]) as source:
                    image = source.convert("RGB")
                np.testing.assert_array_equal(ref.preprocess(image, self.config),
                    transform(image).unsqueeze(0).numpy())
                self.assertEqual(ref.image_quality(image), namespace["image_quality"](image))

    def test_fixtures_byte_order_hashes_inference_and_decisions(self):
        for row in self.manifest["records"]:
            with self.subTest(fixture=row["id"]):
                path = self.folder / row["input_file"]
                self.assertEqual(path.stat().st_size, 602112)
                self.assertEqual(ref.sha256(path), row["input_sha256"])
                self.assertEqual(ref.sha256(self.folder / row["rgb_file"]), row["rgb_sha256"])
                self.assertEqual(ref.sha256(ROOT / row["source_image"]), row["source_sha256"])
                tensor = np.fromfile(path, dtype="<f4").reshape(1, 3, 224, 224)
                logits = ref.onnx_predict(self.session, tensor)[0]
                result = ref.postprocess(logits, row["quality"], self.config)
                np.testing.assert_allclose(logits, row["logits"], rtol=0, atol=.001)
                np.testing.assert_allclose(result["probabilities"], row["probabilities"], rtol=0, atol=.0001)
                for key in ["predicted_class", "quality_passed", "outcome"]:
                    self.assertEqual(result[key], row[key])

    def test_preserves_previous_twelve_fixtures(self):
        old = json.loads((self.model.parent / "android_parity/manifest.json").read_text())
        new = {r["id"]: r for r in self.manifest["records"]}
        for previous in old["records"]:
            current = new[previous["id"]]
            self.assertEqual(previous["input_sha256"], current["input_sha256"])
            np.testing.assert_allclose(current["logits"], previous["logits"], rtol=0, atol=.001)
            self.assertEqual(current["quality"], previous["quality"])

    def test_two_images_per_class_and_validation_membership(self):
        import pandas as pd
        validation = pd.read_csv(ROOT / "results/final_validation_split.csv")
        counts = [0] * 6
        for row in self.manifest["records"]:
            if row["category"] == "development_validation":
                counts[row["label"]] += 1
                self.assertIn(str((ROOT / row["source_image"]).resolve()), set(validation.image_path))
        self.assertEqual(counts, [2] * 6)

    def test_exif_is_deliberately_not_transposed(self):
        row = next(r for r in self.manifest["records"] if r["id"] == "exif_rotation_6")
        with Image.open(ROOT / row["source_image"]) as image:
            self.assertEqual(image.getexif()[274], 6)
            self.assertNotEqual(image.size, ImageOps.exif_transpose(image).size)
            np.testing.assert_array_equal(ref.load_edge_input(ROOT / row["source_image"], self.config),
                                          ref.preprocess(image, self.config))

    def test_threshold_boundaries_are_inclusive(self):
        for case in self.manifest["decision_cases"]:
            with self.subTest(case=case["id"]):
                self.assertEqual(ref.research_outcome(case["malignancy_score"], case["quality"], self.config),
                                 case["outcome"])
        self.assertEqual(self.manifest["decision_cases"][0]["outcome"], "Flagged")
        self.assertEqual(self.manifest["decision_cases"][1]["outcome"], "Not Flagged")

    def test_invalid_inputs_fail_explicitly(self):
        with self.assertRaises(ValueError):
            ref.onnx_predict(self.session, np.zeros((224, 224, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            ref.postprocess(np.array([float("nan")] * 6), {}, self.config)

    def test_quality_nonfinite_is_unresolved(self):
        quality = dict(self.manifest["records"][0]["quality"])
        quality["Sharpness"] = float("nan")
        self.assertEqual(ref.research_outcome(.99, quality, self.config), "Unresolved")

    def test_softmax_is_stable_for_large_logits(self):
        quality = self.manifest["records"][0]["quality"]
        result = ref.postprocess(np.array([10000, 10001, -10000, 0, 10000, 1]), quality, self.config)
        self.assertAlmostEqual(sum(result["probabilities"]), 1., places=6)
        self.assertTrue(0 <= result["normalized_entropy"] <= 1)


if __name__ == "__main__":
    unittest.main()
