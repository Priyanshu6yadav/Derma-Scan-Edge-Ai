import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermascan_edge.attribution import occlusion, deletion_comparison


class AttributionTests(unittest.TestCase):
    def test_occlusion_localizes_a_known_predictor_and_does_not_mutate_input(self):
        config = {"preprocessing": {"size": 224, "padding_color": [128]*3,
                  "pixel_scale": 255., "mean": [.485, .456, .406], "std": [.229, .224, .225]},
                  "decision": {"temperature": 1.}}
        image = np.ones((1, 3, 224, 224), dtype=np.float32)
        initial = image.copy()
        def predict(x):
            result = np.zeros((1, 6), np.float32)
            result[0, 0] = x[0, 0, :32, :32].mean()
            return result
        attribution = occlusion(predict, image, config)
        self.assertEqual(int(attribution["signed_score_drops"].argmax()), 0)
        self.assertGreater(attribution["signed_score_drops"][0, 0], 0)
        np.testing.assert_array_equal(image, initial)
        comparison = deletion_comparison(predict, image, config, attribution)
        self.assertTrue(comparison["high_exceeds_low"])


if __name__ == "__main__":
    unittest.main()
