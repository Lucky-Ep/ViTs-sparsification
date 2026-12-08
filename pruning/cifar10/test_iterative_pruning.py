"""B checks WITHOUT backward(), optimizer updates, or recovery training."""

import unittest

import torch
from transformers import ViTConfig, ViTForImageClassification

from iterative_pruning import ContinuousBatches, compact_preserving_rng, make_schedule, plan_round


class IterativeTests(unittest.TestCase):
    def test_original_based_schedule_and_fixed_total_budget(self):
        schedule = make_schedule(9216, 0.5, 2, 100, 12 * 128)
        self.assertEqual([row["remaining_neurons"] for row in schedule], [6912, 4608])
        self.assertEqual([row["recovery_steps"] for row in schedule], [50, 50])
        self.assertEqual(sum(row["recovery_steps"] for row in make_schedule(9216, 0.3, 3, 100, 1536)), 100)
        self.assertEqual(make_schedule(9216, 0.3, 2, 100, 1536)[-1]["cumulative_removed_neurons"], 2765)

    def test_reranking_uses_current_weights_and_tracks_initial_neurons(self):
        model = ViTForImageClassification(ViTConfig(image_size=16, patch_size=8, hidden_size=12,
            intermediate_size=8, num_hidden_layers=1, num_attention_heads=3, num_labels=3)).eval()
        with torch.no_grad():
            model.vit.encoder.layer[0].intermediate.dense.weight.zero_()
            model.vit.encoder.layer[0].intermediate.dense.bias.copy_(torch.arange(8))
            model.vit.encoder.layer[0].output.dense.weight.zero_()
        schedule = make_schedule(8, 0.5, 2, 100, 1)
        first_plan, mapping = plan_round(model, schedule[0], [list(range(8))], 1)
        self.assertEqual(first_plan["layers"][0]["removed_initial_model_indices"], [0, 1])
        compact = compact_preserving_rng(model, first_plan)
        # Deliberately alter scores, WITHOUT training: the old strongest groups become weak.
        with torch.no_grad():
            compact.vit.encoder.layer[0].intermediate.dense.bias.copy_(torch.tensor([100., 99., 98., 97., .1, .2]))
        second_plan, mapping = plan_round(compact, schedule[1], mapping, 1)
        self.assertEqual(second_plan["layers"][0]["removed_initial_model_indices"], [6, 7])
        self.assertEqual(mapping, [[2, 3, 4, 5]])
        final = compact_preserving_rng(compact, second_plan)
        self.assertEqual(final.config.ffn_intermediate_sizes, [4])

    def test_compaction_does_not_consume_augmentation_rng(self):
        model = ViTForImageClassification(ViTConfig(image_size=16, patch_size=8, hidden_size=12,
            intermediate_size=8, num_hidden_layers=1, num_attention_heads=3, num_labels=3)).eval()
        plan, _ = plan_round(model, make_schedule(8, 0.5, 1, 10, 1)[0], [list(range(8))], 1)
        before = torch.get_rng_state().clone()
        compact_preserving_rng(model, plan)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_data_stream_continues_across_rounds(self):
        loader = [{"indices": torch.tensor([0, 1])}, {"indices": torch.tensor([2, 3])}, {"indices": torch.tensor([4, 5])}]
        stream = ContinuousBatches(loader)
        first_round = iter(stream)
        self.assertEqual(next(first_round)["indices"].tolist(), [0, 1])
        second_round = iter(stream)
        self.assertEqual(next(second_round)["indices"].tolist(), [2, 3])
        self.assertEqual(next(second_round)["indices"].tolist(), [4, 5])
        self.assertEqual(next(second_round)["indices"].tolist(), [0, 1])
        self.assertEqual(stream.samples_seen, 8)

    def test_infeasible_budget_rejected(self):
        with self.assertRaises(ValueError):
            make_schedule(9216, .5, 3, 2, 1536)
        with self.assertRaises(ValueError):
            make_schedule(9216, .99, 2, 100, 1536)


if __name__ == "__main__":
    unittest.main()
