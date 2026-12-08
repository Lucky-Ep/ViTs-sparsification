# C: Group soft-threshold pruning

The default C50 configuration uses `--schedule joint` with five rounds of 100 steps. Each step applies group soft thresholding, then runs a forward pass, backward pass, and AdamW update on one batch. This gives 500 recovery updates and 500 shrinkage opportunities, with 8,000 sample exposures at batch size 16. The older schedule runs shrinkage and recovery in separate phases. Select it with `--schedule legacy-blocks`. The two schedules use separate output directories and reports.

## Train

Use the [CUDA environment](../../README.md#environment) and [CIFAR-10 inputs](README.md#setup). Run from the repository root.

```powershell
python pruning/cifar10/run_soft_threshold.py --device cuda --schedule joint --ratios 0.5 --rounds 5 --total-steps 500 --batch-size 16
```

Add `--plan-only` to read the configuration and preview budgets without loading weights or data or starting training.

## Optimization and calibration

- Use FP32 AdamW, a peak learning rate of 1e-4, 10 warmup steps per round, and cosine decay to 10% of the peak. Weight decay is 0.01 on matrix weights and zero on bias and normalization parameters. The overall gradient norm is clipped at 1.
- The joint schedule preserves AdamW state across steps and rounds. During compaction it slices the first- and second-moment tensors with the corresponding neuron indices and preserves the step count.
- Zeroed groups have their weights, gradients, and Adam moments cleared. The script enforces those zeros again after recovery updates.
- The default `--lambda-scale 0.1` scales the group norm at the budget boundary divided by the sum of the round's learning rates. This heuristic can leave the run short of its requested pruning ratio. Use `--lambda-scale` to tune it or `--lambda-value` to set a fixed value across rounds. The nominal threshold is the current learning rate times lambda, subject to the removal and width limits.
- Validation diagnostics run at the start of a round, every 10 steps, and after compaction. The default subset contains 25 images per class from the 5,000-image held-out pool. Set `--validation-per-class 500` for the full held-out pool or `--diagnostic-every 0` for endpoint diagnostics.
- Diagnostics leave the schedule unchanged. A numerical error stops the run and marks the report as failed. The report tracks the most recent completed checkpoint. Use fresh output and report paths when changing settings.

The matched magnitude control prunes to each round's quota before its first update. It uses zero lambda, the same data stream and learning-rate schedule, and the same approach to AdamW state transfer.

```powershell
python pruning/cifar10/run_soft_threshold.py --device cuda --schedule joint --mode magnitude-control --ratios 0.5 --rounds 5 --total-steps 500
```

For a single-round preview run, use `--ratios 0.1 --rounds 1 --total-steps 100` to target about 10% of the original neurons.

## Groups and pruning limits

Each group contains `fc1.weight[j, :]`, `fc1.bias[j]`, and `fc2.weight[:, j]`, all scaled together. The shared `fc2.bias` is trained through the classification loss and retained during compaction.

Before each update, the script computes the current group norms and estimates how many groups the threshold would zero. In the C50 schedule the cumulative quotas are 922, 1,843, 2,765, 3,686, and 4,608, out of the original 9,216 neurons. The default width floor is 128 active neurons per block. The script can lower the threshold for a block to protect its width and lower the global threshold to avoid exceeding the cumulative quota. Ties at the boundary can leave the run below quota.

After reaching a round's quota, the threshold is set to zero and the remaining AdamW updates continue. The script records any shortfall and advances to the next round. At the end of each round it physically deletes only exact-zero groups and checks compaction against pre-compaction logits. Joint training alternates shrinkage and AdamW updates. The options `--hard-top-up` and `--sparse-steps` are available with the legacy schedule.

## Outputs and diagnostics

The default C50 run writes to `pruning/cifar10/artifacts/group_soft_threshold_joint/rounds5_steps500_seed0/` and the main report is `pruning/cifar10/reports/group_soft_threshold_joint_rounds5_steps500_seed0.json`.

- The `ffn_removed_50pct/` branch contains `initial`, intermediate `round_XX/recovered` checkpoints, and `final`. The requested ratio determines the directory name. The report gives the actual removal ratio.
- The round diagnostics record validation results, original neuron indices, input and output weight norms, activation RMS, and an estimated output contribution. This estimate is the output-column norm times activation RMS across all tokens. Gradient norms use the latest available training batch before clipping.
- The report records shrinkage opportunities, AdamW updates, sample exposures, thresholds, per-step group weight displacement, quota and width safeguards, and validation results. The run directory also contains `run_info.json` and the training and validation split.
- Source files are checked by hash. The script checks compaction with matching inputs and verifies tensors and logits after reloading the saved model.

Use new `--output-dir` and `--report` paths to rerun. The script rejects existing output or report paths. Training runs from the beginning each time.

## Official test-set evaluation

```powershell
python pruning/cifar10/evaluate_cifar10.py --device cuda --model c50 --batch-size 32 --c-root pruning/cifar10/artifacts/group_soft_threshold_joint/rounds5_steps500_seed0 --report pruning/cifar10/reports/cifar10_test_c50_joint.json
```

The evaluator uses all 10,000 official CIFAR-10 test images and reports both requested and actual pruning ratios. For a different joint run, set `--c-root` to the directory containing `ffn_removed_50pct/`. The matched control uses `pruning/cifar10/artifacts/group_magnitude_control_joint/rounds5_steps500_seed0/`. For legacy pre-recovery checkpoints, point `--c-root` at the legacy run and select `--stage pruned`.

## Tests

```powershell
python -m unittest discover -s pruning/cifar10 -p test_soft_threshold.py -v
```

These tests check the threshold formula, quota and tie handling, width floors, compaction, index mapping, diagnostics, and step budgets on small models. Use the training and evaluation commands to measure accuracy on CIFAR-10.
