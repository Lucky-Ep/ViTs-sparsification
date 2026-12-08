# DeiT pruning across model sizes on ImageNet-1K

The experiments use the official non-distilled DeiT checkpoints with their 1,000-class ImageNet heads. Tiny, Small, and Base have FFN intermediate widths of 768, 1,536, and 3,072. The runner shares compaction, magnitude pruning, and recovery code with the [CIFAR-10 experiments](../cifar10/README.md).

## Setup and checks

1. Install the [project dependencies](../../README.md#environment) and place the [official checkpoints](../../README.md#imagenet-1k) in `pruning/imagenet/`.
2. Request access to [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k). Create `pruning/imagenet/.hf_token` and save your Hugging Face read token on a single line. Git ignores this file.
3. Run the checks from the repository root. `--check-data` reads one validation example. `--check-models` strictly loads the selected checkpoints and runs a forward pass.

```powershell
python pruning/imagenet/run_imagenet.py --check-data
python pruning/imagenet/run_imagenet.py --sizes tiny small base --check-models --device cpu
```

## Run the comparisons

Run each command from the repository root. The experiment commands below use CUDA.

```powershell
# Compare the teachers and 50% ISTA pruning on the same 1,024 validation images.
python pruning/imagenet/run_imagenet.py --sizes tiny small base --methods teacher ista --prune-fraction 0.5 --eval-samples 1024 --seed 0 --device cuda

# Evaluate 50% one-shot global magnitude pruning before recovery.
python pruning/imagenet/run_imagenet.py --sizes tiny small base --methods magnitude --prune-fraction 0.5 --eval-samples 1024 --seed 0 --device cuda

# Compare the exact Gram matrix and its rank-256 approximation on Small.
python pruning/imagenet/run_imagenet.py --sizes small --methods ista --gram-rank 0 --device cuda
python pruning/imagenet/run_imagenet.py --sizes small --methods ista --gram-rank 256 --device cuda

# Compare A and B at 500 AdamW steps each. B uses five rounds of 100 steps.
python pruning/imagenet/run_imagenet.py --sizes small --methods a b --rounds 5 --recovery-steps 500 --device cuda

# Match B's target pruning and recovery time to the measured ISTA time.
python pruning/imagenet/run_imagenet.py --sizes tiny --methods b --budget-seconds 4.37 --recovery-samples 160 --device cuda
python pruning/imagenet/run_imagenet.py --sizes small --methods b --budget-seconds 14.48 --recovery-samples 160 --device cuda
python pruning/imagenet/run_imagenet.py --sizes base --methods b --budget-seconds 73.00 --recovery-samples 160 --device cuda

# Evaluate on all 50,000 validation images and save the compact ISTA checkpoint.
python pruning/imagenet/run_imagenet.py --sizes small --methods teacher ista --eval-samples 50000 --save-models --device cuda

# Replace <run> with the generated run directory name before running this command.
python pruning/imagenet/run_imagenet.py --checkpoint "pruning/imagenet/runs/<run>/small-ista" --eval-samples 50000 --device cuda
```

- ISTA defaults to 160 calibration images from the training split. A and B share a recovery subset configuration that defaults to 8,000 training images. Small subsets use a fixed seed and a bounded shuffle buffer. Repeated runs reuse matching subsets from `pruning/imagenet/.cache/subsets/`.
- The labeled validation split provides Top-1 accuracy, Top-5 accuracy, and mean cross-entropy. Calibration, recovery, and evaluation all use the same preprocessing with a 256-pixel short edge, a 224-pixel center crop, and ImageNet normalization. Set `--revision` to pin the dataset commit.
- ISTA uses an equal pruning budget per block in the 50% experiments. The exact Gram solver uses the maximum absolute row sum to set its step size. Low-rank mode builds a Nyström approximation from sampled columns with a diagonal correction and fits the corresponding approximate objective. The defaults are 600 iterations per selection attempt and another 600 for refitting the selected neurons.
- Magnitude pruning, A, and B rank groups globally and keep at least 128 neurons per block by default. The `magnitude` method uses only validation data and performs zero recovery updates.
- Reports are written to `pruning/imagenet/runs/<run>/report.json`, where `<run>` is a UTC-based run ID. ISTA pruning time includes calibration and gate refitting. Timed pruning and recovery exclude initial dataset preparation and final validation. Add `--save-models` to export the resulting checkpoints.
- With `--budget-seconds`, B prunes at the start of each round and runs AdamW within the remaining cumulative time allowance for that round. The default limit is 100 updates per round. B cycles through recovery samples as needed and completes the pruning schedule even if recovery time runs out. Compaction and individual optimizer steps can exceed the target. Reports include the time difference, actual update count, and sample exposures.
- The default batch size is 8. Change `--batch-size` for your hardware or use `--device cpu` for CPU checks.

[Official DeiT model zoo](https://github.com/facebookresearch/deit/blob/main/README_deit.md#model-zoo) · [Hugging Face dataset streaming](https://huggingface.co/docs/datasets/stream)
