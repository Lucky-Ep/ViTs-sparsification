# B: Iterative magnitude pruning

B starts from the original teacher checkpoint. Each round reranks groups by their current L2 norms, removes a portion of FFN neurons, and fine-tunes all remaining parameters. The next round starts from the recovered checkpoint of the preceding round. B uses the group definition, global ranking, and per-layer width floor from [experiment A](ONE_SHOT.md).

## Default protocol

- Run two independent branches targeting 30% and 50% final pruning. Over two rounds, the 30% branch deletes 1,382 then 2,765 neurons cumulatively. The 50% branch deletes 2,304 then 4,608. These counts are based on the original 9,216 neurons.
- Each branch receives 100 total recovery updates, 50 per round, with batch size 16 and 1,600 sample exposures. `--total-steps` controls the total across rounds.
- Use the same seeded 45,000-image training pool and 5,000-image held-out validation pool as [A's recovery run](RECOVERY.md). The data stream continues across rounds. Compaction and checkpoint reload preserve CPU RNG state so model initialization does not change subsequent augmentations.
- Train with FP32 AdamW, a peak learning rate of 1e-4, matrix weight decay of 0.01, and gradient norm clipping at 1. Each round creates a new optimizer and restarts warmup and cosine decay.
- Save the checkpoint after the last update of each round. Training uses the official training data. Test-set evaluation is a separate command.

A and B have the same final parameter count at the same pruning ratio, although the block widths and selected neurons can differ. For an update-matched comparison, use the same total recovery budget for A and B. Equal update counts can still take different amounts of time.

## Setup and training

Use the [CUDA environment](../../README.md#environment) and [CIFAR-10 inputs](README.md#setup). Run from the repository root.

```powershell
python -m pip install -r pruning/cifar10/requirements-cuda.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

# Print the default schedule without loading weights, reading data, or training.
python pruning/cifar10/run_iterative.py --plan-only

# Train the default two branches.
python pruning/cifar10/run_iterative.py --device cuda --rounds 2 --total-steps 100 --batch-size 16
```

The run writes checkpoints to `pruning/cifar10/artifacts/iterative_magnitude/rounds2_steps100_seed0/`. Within each pruning ratio, `final` is the recovered model after the last round, and `final_pruned` is the model immediately after the last pruning step and before the last recovery.

The report at `pruning/cifar10/reports/iterative_magnitude_rounds2_steps100_seed0.json` records per-round removal counts, FFN widths, recovery losses, update counts, sample-order and source-file hashes, and original neuron indices. Use fresh `--output-dir` and `--report` paths for another run. The script rejects a nonempty output directory and does not support resuming training mid-run.

## Official test set

```powershell
python pruning/cifar10/evaluate_cifar10.py --model b --device cuda
python pruning/cifar10/evaluate_cifar10.py --model compare --device cuda
```

The first command evaluates B30 and B50 on all 10,000 CIFAR-10 test images. The second also evaluates the teacher and both recovered A branches. Select one B checkpoint with `--model b30` or `--model b50`. For an alternate B run, pass its output directory with `--iterative-root`. See the [test-set evaluation guide](CIFAR10_TEST.md) for details.

The iterative pruning unit tests cover the cumulative budget, reranking after weight changes, neuron index tracking, cross-round data order, and RNG preservation.
