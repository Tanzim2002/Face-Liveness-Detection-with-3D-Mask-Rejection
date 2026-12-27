import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import evaluate
from src.metrics import error_rates, metrics, select_threshold
from src.model import LivenessCNN
from src.recordings import score
from src.train import fit


class MetricTests(unittest.TestCase):
    def test_counts_and_boundary(self):
        kinds = ["live", "live", "rigid_mask", "flexible_mask", "print", "replay", "paper_mask"]
        scores = [0.50, 0.35, 0.50, 0.49, 0.08, 0.9, 0.3]
        result = metrics(kinds, scores, 0.50)
        self.assertEqual(result["BPCER"], 0.5)
        self.assertEqual(result["APCER"], 2/5)
        self.assertEqual(result["ACER"], 0.45)
        self.assertEqual(result["mask_rejection"], 0.5)
        self.assertEqual(result["APCER_3D"], 0.5)
        self.assertEqual(result["masks_3d"]["n"], 2)
        self.assertEqual(result["by_attack"]["print"]["APCER"], 0)
        self.assertEqual(result["by_attack"]["replay"]["APCER"], 1)
        self.assertIsNone(result["by_attack"]["fake_head"]["APCER"])

    def test_threshold_ties_and_separation(self):
        self.assertEqual(select_threshold([0, 1], [0.2, 0.8])["threshold"], 0.5)
        self.assertEqual(select_threshold([0, 1], [0.6, 0.7])["threshold"], 0.601)
        self.assertEqual(select_threshold([0, 1], [0.5, 0.5])["ACER"], 0.5)

    def test_invalid_inputs(self):
        for scores in [[0.4, float("nan")], [0.5], [0.2, 1.01]]:
            with self.assertRaises(ValueError):
                error_rates([1, 0], scores, 0.5)
        with self.assertRaises(ValueError):
            error_rates([1, 1], [0.2, 0.4], 0.5)
        with self.assertRaisesRegex(ValueError, "No 3D masks"):
            metrics(["live", "print"], [0.6, 0.1], 0.5)

    def test_nearest_correct_is_distinguished(self):
        p = [{"kind": k, "recording": str(i), "score": s}
             for k in ["live", "rigid_mask"]
             for i, s in enumerate([0.1, 0.2, 0.5, 0.8, 0.9])]
        selection = evaluate.review_candidates(p, 0.5)
        self.assertEqual(len(selection), 8)
        self.assertEqual([r["status"] for r in selection].count("error"), 5)
        self.assertEqual(selection[2]["status"], "nearest_correct")
        self.assertEqual(selection[-1]["score"], 0.2)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_reference_model(self):
        model = LivenessCNN()
        self.assertEqual(model.parameter_count, 36129)
        crops = torch.zeros(2, 3, 112, 112)
        self.assertEqual(model(crops).shape, (2,))

    def test_probability_averaging(self):
        frames = torch.tensor([[0., 2.], [-2., 4.]])
        loader = DataLoader(TensorDataset(frames, torch.tensor([1, 0])), batch_size=2)
        labels, scores = score(torch.nn.Identity(), loader, "cpu")
        self.assertEqual(labels, [1, 0])
        np.testing.assert_allclose(scores, frames.sigmoid().mean(1).numpy(), atol=1e-7)
        self.assertFalse(np.allclose(scores, frames.mean(1).sigmoid().numpy()))

    def test_early_stop_retains_best_epoch(self):
        data = TensorDataset(torch.zeros(2, 2, 3, 112, 112), torch.tensor([0, 1]))
        batches = DataLoader(data, batch_size=2)
        with patch("src.train.score", return_value=([0, 1], [0.2, 0.7])), redirect_stdout(io.StringIO()):
            best, history = fit(batches, batches, "cpu", epochs=8, patience=2, lr=0.001)
        self.assertEqual(len(history), 3)
        self.assertEqual(best["validation"]["epoch"], 1)
        self.assertEqual(best["validation"]["threshold"], 0.5)
        LivenessCNN().load_state_dict(best["state"])


class CachedResultTests(unittest.TestCase):
    def test_cached_render_and_second_pass_guard(self):
        with TemporaryDirectory() as folder:
            cache = Path(folder) / "predictions.json"
            result = Path(folder) / "metrics.json"
            cache.write_text(json.dumps({
                "threshold": 0.75, "selected_epoch": 1, "settings": {"stopped_epoch": 2},
                "predictions": [
                    {"kind": "live", "recording": "a", "score": 0.7},
                    {"kind": "flexible_mask", "recording": "b", "score": 0.6}],
            }))
            with patch.object(evaluate, "SCORES", cache), patch.object(evaluate, "RESULT", result), \
                    patch.object(evaluate, "score") as infer, redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "already exist"):
                    evaluate.score_once(Path(folder))
                evaluate.render()
                self.assertEqual(json.loads(result.read_text())["BPCER"], 1.0)
                old = result.read_bytes()
                evaluate.render()
                self.assertEqual(old, result.read_bytes())
                self.assertGreater((Path(folder)/"error_curve.png").stat().st_size, 1000)
                infer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
