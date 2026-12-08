"""C checks using tensor edits and inference ONLY: no backward/optimizer steps."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

from evaluate_cifar10 import checkpoint_path
from iterative_pruning import compact_preserving_rng
from joint_soft_threshold import enforce_zero_groups, make_adamw, prepare_joint_step, transfer_adamw_state
from run_soft_threshold import resolve_schedule, run_variant
from soft_threshold import apply_group_prox, group_norms, hard_prune_to_quota, protected_thresholds, zero_group_plan
from sparsity_diagnostics import diagnose, diagnostic_indices


def tiny_model(width=4, layers=1):
    return ViTForImageClassification(ViTConfig(image_size=16, patch_size=8, hidden_size=4,
        intermediate_size=width, num_hidden_layers=layers, num_attention_heads=2, num_labels=2)).eval()


class SoftThresholdTests(unittest.TestCase):
    def test_actual_weights_biases_share_one_scale(self):
        model = tiny_model()
        first, second = model.vit.encoder.layer[0].intermediate.dense, model.vit.encoder.layer[0].output.dense
        with torch.no_grad():
            first.weight.zero_()
            first.bias.zero_()
            second.weight.zero_()
            first.weight[0, :2] = torch.tensor([.03, -.04])
            first.bias[0] = .10
            second.weight[:2, 0] = torch.tensor([.06, -.08])
            first.bias[1:] = torch.tensor([.01, 1., 2.])
        output_bias = second.bias.detach().clone()
        before = first.weight.detach().clone()
        self.assertAlmostEqual(float(group_norms(model)[0]["group_l2"][0]), .15, places=6)
        result = apply_group_prox(model, threshold=.06, max_zero_groups=2, min_width=1)
        torch.testing.assert_close(first.weight[0], before[0] * .6)
        torch.testing.assert_close(first.bias[0], torch.tensor(.06))
        torch.testing.assert_close(second.weight[:2, 0], torch.tensor([.036, -.048]))
        self.assertTrue(torch.equal(second.bias, output_bias))
        self.assertEqual(result["zero_groups"], 1)

    def test_quota_ties_and_layer_floor(self):
        thresholds, info = protected_thresholds([torch.tensor([.1, .2, .2, 1.])], 1., 2, 1)
        self.assertTrue(info["quota_limited"])
        self.assertLess(thresholds[0], .2)
        self.assertEqual(info["predicted_new_zero_groups"], 1)
        thresholds, info = protected_thresholds([torch.tensor([.1, .2, .3]), torch.tensor([.4, .5, .6])], 1., 4, 2)
        self.assertEqual(info["predicted_new_zero_groups"], 2)
        self.assertTrue(all(info["floor_limited_layers"]))
        self.assertLess(thresholds[0], .2)
        self.assertGreaterEqual(thresholds[1], .4)

    def test_reached_quota_disables_shrinkage_and_errors_are_atomic(self):
        model = tiny_model()
        state = {key: value.clone() for key, value in model.state_dict().items()}
        apply_group_prox(model, threshold=100., max_zero_groups=0, min_width=1)
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in state.items()))
        with self.assertRaises(ValueError):
            apply_group_prox(model, threshold=float("nan"), max_zero_groups=1, min_width=1)
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in state.items()))

    def test_exact_zero_compaction_and_initial_identity(self):
        model = tiny_model()
        first, second = model.vit.encoder.layer[0].intermediate.dense, model.vit.encoder.layer[0].output.dense
        with torch.no_grad():
            first.weight[1].zero_()
            first.bias[1].zero_()
            second.weight[:, 1].zero_()
        plan, mapping = zero_group_plan(model, [[4, 7, 8, 12]], 20, 1)
        self.assertEqual(mapping, [[4, 8, 12]])
        self.assertEqual(plan["layers"][0]["removed_initial_model_indices"], [7])
        self.assertEqual(plan["cumulative_removed_neurons"], 17)
        compact = compact_preserving_rng(model, plan)
        pixels = torch.randn(2, 3, 16, 16)
        with torch.inference_mode():
            torch.testing.assert_close(model(pixel_values=pixels).logits, compact(pixel_values=pixels).logits,
                                       rtol=1e-4, atol=1e-5)

    def test_hard_top_up_tracks_only_additional_nonzero_groups(self):
        model = tiny_model()
        first, second = model.vit.encoder.layer[0].intermediate.dense, model.vit.encoder.layer[0].output.dense
        with torch.no_grad():
            first.weight.zero_()
            second.weight.zero_()
            first.bias.copy_(torch.tensor([0., .1, .2, .3]))
        result = hard_prune_to_quota(model, 2, 1)
        self.assertEqual(result["additional_nonzero_groups_removed"], 1)
        self.assertEqual(result["additional_local_indices_per_layer"], [[1]])

    def test_validation_diagnostics_preserve_weights_rng_and_mode(self):
        model = tiny_model().train()
        pixels = torch.randn(2, 3, 16, 16)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        result = diagnose(model, [{"pixel_values": pixels, "labels": torch.tensor([0, 1])}], [list(range(4))], 2)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in before.items()))
        self.assertTrue(all(value.grad is None for value in model.parameters()))
        self.assertEqual(len(result["layers"][0]["activation_rms"]), 4)
        self.assertEqual(result["summary"]["samples"], 2)
        self.assertEqual(diagnostic_indices([0, 0, 1, 1], [0, 1, 2, 3], 1, 0),
                         diagnostic_indices([0, 0, 1, 1], [0, 1, 2, 3], 1, 0))

    def test_500_step_schedule_and_c_test_paths(self):
        args = SimpleNamespace(model_dir=Path(__file__).resolve().parent.parent, ratios=[.5], min_width=128,
            sparse_steps=30, batch_size=16, threads=1, validation_per_class=25, diagnostic_every=10,
            warmup_steps=10, sparse_lr=.001, recovery_lr=.0001, lambda_scale=1., lambda_value=None,
            weight_decay=.01, mode="soft-threshold", hard_top_up=False, rounds=5, total_steps=500)
        _, _, variants = resolve_schedule(args)
        rounds = variants[0]["rounds"]
        self.assertEqual([row["cumulative_removed_neurons"] for row in rounds], [922, 1843, 2765, 3686, 4608])
        self.assertTrue(all(row["sparse_steps"] == 30 and row["recovery_steps"] == 70 for row in rounds))
        self.assertEqual(sum(row["total_steps"] for row in rounds), 500)
        self.assertEqual(checkpoint_path("c50", "recovered", Path("a"), Path("b"), Path("c")),
                         Path("c/ffn_removed_50pct/final"))

    def test_joint_schedule_preserves_all_500_adamw_updates(self):
        args = SimpleNamespace(model_dir=Path(__file__).resolve().parent.parent, ratios=[.5], min_width=128,
            schedule="joint", sparse_steps=None, batch_size=16, threads=1, validation_per_class=25,
            diagnostic_every=10, warmup_steps=10, sparse_lr=.001, recovery_lr=.0001, lambda_scale=.1,
            lambda_value=None, weight_decay=.01, mode="soft-threshold", hard_top_up=False, rounds=5, total_steps=500)
        _, _, variants = resolve_schedule(args)
        rounds = variants[0]["rounds"]
        self.assertTrue(all(row["joint_steps"] == row["adamw_updates"] == 100 for row in rounds))
        self.assertEqual(sum(row["adamw_updates"] for row in rounds), 500)
        self.assertTrue(all("sparse_steps" not in row and "recovery_steps" not in row for row in rounds))
        args.sparse_steps = 30
        with self.assertRaises(ValueError):
            resolve_schedule(args)

    def test_dead_groups_clear_historical_adam_moments_and_gradients(self):
        model = tiny_model()
        first, second = model.vit.encoder.layer[0].intermediate.dense, model.vit.encoder.layer[0].output.dense
        with torch.no_grad():
            first.weight.zero_()
            second.weight.zero_()
            first.bias.copy_(torch.tensor([.01, 1., 2., 3.]))
        optimizer = make_adamw(model, 1e-4, .01)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
            optimizer.state[parameter] = {"step": torch.tensor(7.), "exp_avg": torch.ones_like(parameter),
                                          "exp_avg_sq": torch.ones_like(parameter)}
        _, masks = prepare_joint_step(model, optimizer, threshold=.02, max_zero_groups=1, min_width=1)
        self.assertEqual(masks[0].tolist(), [True, False, False, False])
        self.assertTrue(torch.equal(optimizer.state[first.weight]["exp_avg"][0], torch.zeros(4)))
        self.assertTrue(torch.equal(optimizer.state[second.weight]["exp_avg_sq"][:, 0], torch.zeros(4)))
        self.assertEqual(float(first.bias.grad[0]), 0.)
        self.assertTrue(torch.equal(optimizer.state[second.bias]["exp_avg"], torch.ones(4)))
        with torch.no_grad():
            first.weight[0].fill_(1.)  # Simulate an external drift, with no optimizer step.
        enforce_zero_groups(model, masks, optimizer)
        self.assertTrue(torch.equal(first.weight[0], torch.zeros(4)))

    def test_compaction_slices_adam_state_and_preserves_step_counters(self):
        model = tiny_model()
        first, second = model.vit.encoder.layer[0].intermediate.dense, model.vit.encoder.layer[0].output.dense
        with torch.no_grad():
            first.weight[1].zero_()
            first.bias[1].zero_()
            second.weight[:, 1].zero_()
        optimizer = make_adamw(model, 1e-4, .01)
        for parameter in model.parameters():
            optimizer.state[parameter] = {"step": torch.tensor(42.),
                "exp_avg": torch.arange(parameter.numel(), dtype=parameter.dtype).reshape(parameter.shape),
                "exp_avg_sq": torch.ones_like(parameter)}
        plan, _ = zero_group_plan(model, [list(range(4))], 4, 1)
        compact = compact_preserving_rng(model, plan)
        transferred = transfer_adamw_state(model, compact, optimizer, plan)
        new_first = compact.vit.encoder.layer[0].intermediate.dense
        new_second = compact.vit.encoder.layer[0].output.dense
        torch.testing.assert_close(transferred.state[new_first.weight]["exp_avg"],
                                   optimizer.state[first.weight]["exp_avg"][[0, 2, 3]])
        torch.testing.assert_close(transferred.state[new_second.weight]["exp_avg"],
                                   optimizer.state[second.weight]["exp_avg"][:, [0, 2, 3]])
        self.assertEqual(float(transferred.state[new_first.weight]["step"]), 42.)
        self.assertEqual(transferred.param_groups[0]["weight_decay"], .01)
        self.assertEqual(transferred.param_groups[1]["weight_decay"], 0.)

    def test_checkpoint_and_report_pipeline_without_training(self):
        processor = ViTImageProcessor(size={"height": 16, "width": 16})
        model = ViTForImageClassification(ViTConfig(image_size=16, patch_size=8, hidden_size=4,
            intermediate_size=4, num_hidden_layers=1, num_attention_heads=2, num_labels=10)).eval()
        fake_cifar = SimpleNamespace(classes=[model.config.id2label[index] for index in range(10)],
                                     targets=[0, 1, 0, 1], data=np.zeros((4, 32, 32, 3), dtype=np.uint8))
        args = SimpleNamespace(model_dir=Path("unused"), seed=0, batch_size=2, mode="soft-threshold",
            min_width=1, lambda_value=.1, lambda_scale=1., sparse_lr=.001, diagnostic_every=1,
            hard_top_up=False, recovery_lr=.0001, weight_decay=.01, warmup_steps=0,
            rounds=1, total_steps=2)
        schedule = {"requested_final_fraction": .5, "rounds": [{"round": 1,
            "cumulative_removed_neurons": 2, "sparse_steps": 1, "recovery_steps": 1, "total_steps": 2}]}

        def fake_sparse(current, stream, **settings):
            batch = next(stream)
            apply_group_prox(current, threshold=.1, max_zero_groups=2, min_width=1)
            return {"steps": settings["steps"], "samples_seen": len(batch["labels"])}

        def fake_recovery(current, stream, **settings):
            batch = next(stream)
            return {"steps": settings["steps"], "samples_seen": len(batch["labels"])}

        workspace = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="c-pipeline-test-", dir=workspace) as directory:
            output = Path(directory).resolve()
            self.assertTrue(output.is_relative_to(workspace))
            report = {"variants": []}
            config = {"hidden_size": 4}
            with patch("run_soft_threshold.load_teacher", return_value=SimpleNamespace(model=model, processor=processor)), \
                 patch("run_soft_threshold.train_sparse", side_effect=fake_sparse), \
                 patch("run_soft_threshold.train_full_recovery", side_effect=fake_recovery):
                run_variant(args, config, 4, schedule, fake_cifar, [0, 1], [2, 3], output,
                            report, output / "report.json", torch.device("cpu"), torch.zeros(2, 3, 16, 16))
            variant = report["variants"][0]
            self.assertEqual(variant["status"], "completed")
            self.assertEqual(variant["total_steps"], 2)
            self.assertEqual(variant["total_samples_seen"], 4)
            self.assertTrue((Path(variant["final_checkpoint"]) / "model.safetensors").is_file())
            manifest = json.loads((Path(variant["final_checkpoint"]) / "pruning_manifest.json").read_text())
            self.assertEqual(manifest["cumulative_removed_neurons"], variant["achieved_removed_neurons"])

    def test_joint_pipeline_has_no_separate_recovery_phase(self):
        processor = ViTImageProcessor(size={"height": 16, "width": 16})
        model = ViTForImageClassification(ViTConfig(image_size=16, patch_size=8, hidden_size=4,
            intermediate_size=8, num_hidden_layers=1, num_attention_heads=2, num_labels=10)).eval()
        fake_cifar = SimpleNamespace(classes=[model.config.id2label[index] for index in range(10)],
                                     targets=[0, 1, 0, 1], data=np.zeros((4, 32, 32, 3), dtype=np.uint8))
        args = SimpleNamespace(model_dir=Path("unused"), seed=0, batch_size=2, mode="soft-threshold",
            schedule="joint", min_width=1, lambda_value=None, lambda_scale=.1, sparse_lr=.001,
            diagnostic_every=1, hard_top_up=False, recovery_lr=.0001, weight_decay=.01,
            warmup_steps=0, rounds=2, total_steps=4)
        schedule = {"requested_final_fraction": .5, "rounds": [
            {"round": index, "cumulative_removed_neurons": index * 2, "joint_steps": 2, "total_steps": 2}
            for index in (1, 2)]}

        def fake_joint(current, stream, optimizer, **settings):
            for _ in range(settings["steps"]):
                next(stream)
            settings["diagnostic"](settings["steps"], [torch.zeros(8)])
            return {"steps": settings["steps"], "adamw_updates": settings["steps"],
                    "forward_backward_passes": settings["steps"], "shrink_operations": settings["steps"],
                    "hard_pruning": {"additional_nonzero_groups_removed": 0}}

        workspace = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="c-joint-test-", dir=workspace) as directory:
            output = Path(directory).resolve()
            self.assertTrue(output.is_relative_to(workspace))
            report = {"variants": []}
            with patch("run_soft_threshold.load_teacher", return_value=SimpleNamespace(model=model, processor=processor)), \
                 patch("run_soft_threshold.train_joint", side_effect=fake_joint), \
                 patch("run_soft_threshold.train_sparse", side_effect=AssertionError("Joint must not run SGD phase")), \
                 patch("run_soft_threshold.train_full_recovery", side_effect=AssertionError("Joint must not add recovery phase")):
                run_variant(args, {"hidden_size": 4}, 8, schedule, fake_cifar, [0, 1], [2, 3], output,
                            report, output / "report.json", torch.device("cpu"), torch.zeros(2, 3, 16, 16))
            variant = report["variants"][0]
            self.assertEqual(variant["adamw_updates"], 4)
            self.assertEqual(variant["shrink_operations"], 4)
            self.assertEqual(variant["forward_backward_passes"], 4)
            self.assertEqual(variant["total_samples_seen"], 8)
            self.assertFalse(variant["target_reached"])
            self.assertTrue((Path(variant["final_checkpoint"]) / "model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
