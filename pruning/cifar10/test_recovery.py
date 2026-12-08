"""Verify actual gradient recovery, source isolation, and data splitting."""

import unittest

import torch
from transformers import ViTConfig, ViTForImageClassification

from pruning import compact_model, select_groups
from recovery import stratified_split, train_full_recovery


class RecoveryTests(unittest.TestCase):
    def test_full_recovery_updates_backbone_and_head_without_regrowing_neurons(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        source = ViTForImageClassification(ViTConfig(
            image_size=16, patch_size=8, hidden_size=12, intermediate_size=8,
            num_hidden_layers=1, num_attention_heads=3, num_labels=3,
        )).eval().requires_grad_(False)
        snapshots = {name: value.clone() for name, value in source.state_dict().items()}
        model = compact_model(source, select_groups(source, 0.5, min_width=1))
        tracked = ("classifier.weight", "vit.encoder.layer.0.intermediate.dense.weight",
                   "vit.encoder.layer.0.attention.attention.query.weight")
        before = {name: model.state_dict()[name].clone() for name in tracked}
        batches = [{"pixel_values": torch.randn(2, 3, 16, 16), "labels": torch.tensor([0, 1]), "indices": torch.tensor([4, 7])}]
        metrics = train_full_recovery(model, batches, steps=2, learning_rate=1e-3, warmup_steps=0)
        for name in tracked:
            self.assertFalse(torch.equal(before[name], model.state_dict()[name]), name)
        self.assertEqual(model.config.ffn_intermediate_sizes, [4])
        self.assertEqual(metrics["steps"], 2)
        self.assertEqual(metrics["samples_seen"], 4)
        self.assertEqual(metrics["trainable_parameters_during_recovery"], sum(parameter.numel() for parameter in model.parameters()))
        self.assertTrue(all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters()))
        self.assertFalse(model.training)
        for name, value in snapshots.items():
            self.assertTrue(torch.equal(value, source.state_dict()[name]), name)

    def test_stratified_split_is_disjoint_and_reproducible(self):
        labels = [0] * 10 + [1] * 10
        first = stratified_split(labels, validation_per_class=2, seed=3)
        self.assertEqual(first, stratified_split(labels, validation_per_class=2, seed=3))
        train, validation = first
        self.assertEqual(len(train), 16)
        self.assertEqual(len(validation), 4)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(sorted(train + validation), list(range(20)))
        self.assertEqual([labels[index] for index in validation].count(0), 2)


if __name__ == "__main__":
    unittest.main()
