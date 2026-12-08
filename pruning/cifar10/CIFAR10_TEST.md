# Official CIFAR-10 test-set evaluation

`evaluate_cifar10.py` reads all 10,000 images from the official CIFAR-10 test split (`train=False`) in order. It uses each checkpoint's image processor and reports Top-1 accuracy, sample-weighted mean cross-entropy, and a confusion matrix. The final partial batch is included. Evaluation leaves the checkpoints unchanged.

## Run

Complete the [CIFAR-10 setup](README.md#setup) and generate the checkpoints for the methods you plan to evaluate. Run from the repository root.

```powershell
# Teacher baseline.
python pruning/cifar10/evaluate_cifar10.py --model teacher --device cuda

# A30 and A50 after the default 100-step recovery runs.
python pruning/cifar10/evaluate_cifar10.py --model a30 --device cuda
python pruning/cifar10/evaluate_cifar10.py --model a50 --device cuda

# Evaluate the teacher, A30, and A50 in one report.
python pruning/cifar10/evaluate_cifar10.py --model all --device cuda
```

The default report is `pruning/cifar10/reports/cifar10_test_<model>_recovered.json`, and the terminal prints a `RESULT` line. A complete run reports `status=passed` and sets `complete_official_test_set=true` for each model. Set `--report` to choose another location.

The default recovery directory for A is `pruning/cifar10/artifacts/one_shot_recovery/steps100_seed0/`. Use `--recovered-root` for an alternate recovery directory or `--stage pruned` to load the saved pre-recovery A models. Use `--model b` for the two B models or `--model compare` for the teacher, A30, A50, B30, and B50. Specify alternate B outputs with `--iterative-root`. See the [stage C guide](SOFT_THRESHOLD_C.md#official-test-set-evaluation) for a C example.

To evaluate another compact checkpoint, such as the all-block ISTA variant, pass its saved checkpoint directory explicitly.

```powershell
python pruning/cifar10/evaluate_cifar10.py --checkpoint pruning/cifar10/ista_reconstruction/artifacts/all_blocks_keep384_seed0/ista_refit --device cuda
```

The default device is CUDA, with batch size 32 and four CPU threads. If CUDA is unavailable, explicitly select `--device cpu`. Adjust `--batch-size` and `--threads` as needed. Evaluation time includes data processing. Unit tests cover metric aggregation using synthetic logits and uneven batches.
