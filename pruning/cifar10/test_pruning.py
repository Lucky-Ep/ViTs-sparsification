"""Check global selection, structural equivalence, and compact checkpoint reload."""

import copy
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import ViTConfig, ViTForImageClassification

from pruning import compact_model, load_compact_model, masked_reference, projections, select_groups


class PruningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.model = ViTForImageClassification(ViTConfig(
            image_size=16, patch_size=8, hidden_size=12, intermediate_size=8,
            num_hidden_layers=2, num_attention_heads=3, num_labels=3,
        )).eval()
        self.pixels = torch.randn(2, 3, 16, 16)

    def test_global_ranking_and_layer_floor(self):
        with torch.no_grad():
            for layer_index, (first, second) in enumerate(projections(self.model)):
                first.weight.zero_()
                first.bias.copy_(torch.arange(8) + layer_index * 100)
                second.weight.zero_()
        plan = select_groups(self.model, 0.5, min_width=2)
        self.assertEqual(plan["removed_neuron_count"], 8)
        self.assertEqual(plan["layers"][0]["removed_indices"], list(range(6)))
        self.assertEqual(plan["layers"][1]["removed_indices"], [0, 1])
        with self.assertRaises(ValueError):
            select_groups(self.model, 0.9, min_width=2)

    def test_compaction_preserves_masked_function_and_other_weights(self):
        plan = select_groups(self.model, 0.375, min_width=2)
        original = copy.deepcopy(self.model.state_dict())
        compact = compact_model(self.model, plan)
        masked = masked_reference(self.model, plan)
        with torch.no_grad():
            torch.testing.assert_close(compact(self.pixels).logits, masked(self.pixels).logits, rtol=1e-4, atol=1e-5)
        removed = plan["removed_neuron_count"] * 25  # 12 + bias + 12 parameters per group.
        self.assertEqual(sum(x.numel() for x in self.model.parameters()) - sum(x.numel() for x in compact.parameters()), removed)
        changed_keys = {
            f"vit.encoder.layer.{index}.{suffix}"
            for index in range(2)
            for suffix in ("intermediate.dense.weight", "intermediate.dense.bias", "output.dense.weight")
        }
        for key, value in original.items():
            self.assertTrue(torch.equal(value, self.model.state_dict()[key]))
            if key not in changed_keys:
                self.assertTrue(torch.equal(value, compact.state_dict()[key]))
        # The FFN output bias must stay unchanged too.
        for dense, small in zip(projections(self.model), projections(compact)):
            self.assertTrue(torch.equal(dense[1].bias, small[1].bias))

    def test_unequal_layer_widths_reload_exactly(self):
        plan = select_groups(self.model, 0, min_width=1)
        for entry, keep in zip(plan["layers"], ([0, 2, 7], [1, 3, 4, 5, 6])):
            entry.update(kept_indices=list(keep), removed_indices=[j for j in range(8) if j not in keep], retained_width=len(keep))
        compact = compact_model(self.model, plan)
        workspace = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="pruning-test-", dir=workspace) as temporary:
            directory = Path(temporary).resolve()
            self.assertTrue(directory.is_relative_to(workspace))
            compact.save_pretrained(directory, safe_serialization=True)
            reloaded = load_compact_model(directory)
            self.assertEqual([first.out_features for first, _ in projections(reloaded)], [3, 5])
            for key, value in compact.state_dict().items():
                self.assertTrue(torch.equal(value, reloaded.state_dict()[key]), key)
            with torch.no_grad():
                # Parameters must be bit-identical; execution may differ by FP32 roundoff.
                torch.testing.assert_close(compact(self.pixels).logits, reloaded(self.pixels).logits, rtol=1e-5, atol=1e-7)

    def test_zero_pruning_and_invalid_plan(self):
        plan = select_groups(self.model, 0, min_width=1)
        compact = compact_model(self.model, plan)
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.pixels).logits, compact(self.pixels).logits, rtol=0, atol=0)
        plan["layers"][0]["kept_indices"] = [0, 0]
        with self.assertRaises(ValueError):
            compact_model(self.model, plan)


if __name__ == "__main__":
    unittest.main()
