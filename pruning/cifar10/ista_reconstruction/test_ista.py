"""Numerical and tiny-model checks for the single-block reconstruction pilot."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

from run_ista import check_compaction, collect_gram, compact_with_gates, run_sequential
from sparse_fit import atom_gram, choose_support, reconstruction_metrics, refit_gates


class ReconstructionTests(unittest.TestCase):
    def test_implicit_gram_matches_explicit_atoms_and_output_error(self):
        activations = torch.tensor([[1., 2., -1.], [3., 0., 1.]], dtype=torch.float64)
        weight = torch.tensor([[1., -1., 2.], [0., 3., -2.]], dtype=torch.float64)
        atoms = (activations[:, None, :] * weight[None, :, :]).reshape(-1, 3)
        gram = atom_gram(activations.T @ activations / len(activations), weight)
        torch.testing.assert_close(gram, atoms.T @ atoms / len(activations))
        gates = torch.tensor([.5, 0., 1.1], dtype=torch.float64)
        error = ((activations * gates - activations) @ weight.T).square().mean()
        self.assertAlmostEqual(reconstruction_metrics(gram, gates, 2)["mse"], float(error))

    def test_nonnegative_refit_recovers_known_gate_on_fixed_support(self):
        gram = torch.tensor([[4., 1.], [1., 1.]], dtype=torch.float64)
        retained, result = choose_support(gram, 1)
        self.assertEqual(retained, [0])
        self.assertGreater(result["normalized_coefficients"][0], 0)
        gates = refit_gates(gram, retained)
        torch.testing.assert_close(gates, torch.tensor([1.25, 0.], dtype=torch.float64))
        self.assertLess(reconstruction_metrics(gram, gates, 1)["mse"], 1.0)

    def test_heldout_hook_and_compaction_of_scaled_columns(self):
        model = ViTForImageClassification(ViTConfig(image_size=16, patch_size=8, hidden_size=12,
            intermediate_size=4, num_hidden_layers=2, num_attention_heads=3, num_labels=3)).eval()
        pixels = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(7))
        layer = model.vit.encoder.layer[1]
        original_weight = layer.output.dense.weight.detach().clone()
        gram, tokens, metrics = collect_gram(model, 1, [{"pixel_values": pixels, "labels": torch.tensor([0, 1])}],
                                            2, measure_accuracy=True)
        self.assertEqual(tokens, 10)
        self.assertEqual(metrics["evaluated_samples"], 2)
        self.assertEqual(gram.shape, (4, 4))
        gates = torch.tensor([.5, 0., 1.5, 0.], dtype=torch.float64)
        compact, plan = compact_with_gates(model, 1, [0, 2], gates, "test_ista")
        self.assertEqual(compact.config.ffn_intermediate_sizes, [4, 2])
        self.assertEqual(plan["removed_neuron_count"], 2)
        check_compaction(model, compact, 1, gates, pixels)
        torch.testing.assert_close(layer.output.dense.weight, original_weight, atol=0., rtol=0.)

    def test_sequential_pass_uses_compacted_prefix_and_records_all_layers(self):
        model = ViTForImageClassification(ViTConfig(image_size=16, patch_size=8, hidden_size=12,
            intermediate_size=4, num_hidden_layers=2, num_attention_heads=3, num_labels=3)).eval()
        pixels = torch.randn(4, 3, 16, 16, generator=torch.Generator().manual_seed(17))
        calibration = DataLoader([{"pixel_values": pixels[i], "labels": i} for i in (0, 1)], batch_size=2)
        heldout = DataLoader([{"pixel_values": pixels[i], "labels": i - 2} for i in (2, 3)], batch_size=2)
        args = SimpleNamespace(keep=2, lambda_ratio=.05, ista_steps=60, refit_steps=60, device="cpu")
        report = {"results": []}
        workspace = Path(__file__).resolve().parent
        with TemporaryDirectory(prefix="sequential-test-", dir=workspace) as directory:
            output = Path(directory).resolve()
            self.assertTrue(output.is_relative_to(workspace))
            with patch("run_ista.collect_gram", wraps=collect_gram) as traced:
                run_sequential(args, model, ViTImageProcessor(size=16), calibration, heldout, output, report)
            second_block_calibrations = [call for call in traced.call_args_list
                                         if call.args[1] == 1 and not call.kwargs.get("measure_accuracy")]
            self.assertEqual(len(second_block_calibrations), 3)
            for call in second_block_calibrations:
                self.assertEqual(call.args[0].config.ffn_intermediate_sizes, [2, 4])
            for result in report["results"]:
                self.assertEqual(result["model"]["ffn_widths"], [2, 2])
                manifest = json.loads((Path(result["checkpoint"]) / "pruning_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual([layer["original_width"] for layer in manifest["layers"]], [4, 4])
                self.assertEqual(manifest["removed_neuron_count"], 4)


if __name__ == "__main__":
    unittest.main()
