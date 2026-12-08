"""Check dataset metrics on uneven batches without consuming the test set."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from evaluate_cifar10 import checkpoint_path, evaluate_loader, requested_models


class FixedLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, pixel_values):
        return SimpleNamespace(logits=pixel_values + self.anchor)


class EvaluationTests(unittest.TestCase):
    def test_b_model_selection_and_checkpoint_paths(self):
        self.assertEqual(requested_models("b"), ["b30", "b50"])
        self.assertEqual(requested_models("all"), ["teacher", "a30", "a50"])
        self.assertEqual(len(requested_models("compare")), 5)
        self.assertEqual(checkpoint_path("b30", "recovered", Path("a"), Path("b")), Path("b/ffn_removed_30pct/final"))
        self.assertEqual(checkpoint_path("b50", "pruned", Path("a"), Path("b")), Path("b/ffn_removed_50pct/final_pruned"))

    def test_uneven_batch_weighting_correct_count_and_confusion(self):
        logits = torch.tensor([[3., 1.], [0., 2.], [1., 3.]])
        labels = torch.tensor([0, 1, 0])
        model = FixedLogits()
        loader = [{"pixel_values": logits[:2], "labels": labels[:2]},
                  {"pixel_values": logits[2:], "labels": labels[2:]}]
        result = evaluate_loader(model, loader, num_classes=2, expected_samples=3, progress_every=0)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["evaluated_samples"], 3)
        self.assertAlmostEqual(result["top1_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["mean_cross_entropy"], float(torch.nn.functional.cross_entropy(logits, labels)), places=6)
        self.assertEqual(result["confusion_matrix_rows_true_columns_predicted"], [[1, 1], [0, 1]])
        self.assertIsNone(model.anchor.grad)
        self.assertFalse(model.training)
        self.assertEqual(float(model.anchor.detach()), 0.)

    def test_missing_samples_rejected(self):
        loader = [{"pixel_values": torch.zeros(2, 2), "labels": torch.zeros(2, dtype=torch.long)}]
        with self.assertRaises(RuntimeError):
            evaluate_loader(FixedLogits(), loader, num_classes=2, expected_samples=3, progress_every=0)


if __name__ == "__main__":
    unittest.main()
