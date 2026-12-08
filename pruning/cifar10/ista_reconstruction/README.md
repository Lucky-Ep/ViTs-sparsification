# ISTA reconstruction on CIFAR-10

The default run prunes the first encoder block (`--block 0`), reducing its FFN intermediate width from 768 to 384. Calibration uses 16 images per class from the training pool, and evaluation uses 25 images per class from a separate held-out pool. All three variants use the same teacher, block, retained width, and validation images.

| Variant | Neuron selection and refitting |
| --- | --- |
| `magnitude` | Rank neurons by group norm and keep their original weights. |
| `magnitude_refit` | Use the same magnitude-selected neurons and refit their output gates. |
| `ista_refit` | Select neurons with ISTA starting from zero gates, then refit the selected gates. |

The gate fit uses frozen FFN activations and `fc2` weights. It constructs the dictionary Gram matrix from activation second moments and dot products of output weights, avoiding the need to store each neuron's complete output tensor. ISTA applies nonnegative soft thresholding to normalized coefficients and ranks them to obtain the requested width. If too few coefficients are positive, it retries with a smaller penalty and records the positive count for each attempt. After selection, both refit variants start from unit gates and solve a nonnegative reconstruction problem without an L1 penalty.

## Run the experiment

Complete the [CIFAR-10 setup](../README.md#setup), then run these commands from the repository root.

```powershell
python pruning/cifar10/ista_reconstruction/run_ista.py --device cuda --block 0 --keep 384
python pruning/cifar10/ista_reconstruction/run_ista.py --device cuda --all-blocks --keep 384
```

Add `--plan-only` to preview settings without running the experiment. The single-block run saves `report.json` and three compact checkpoints under `pruning/cifar10/ista_reconstruction/artifacts/block00_keep384_seed0/`. Use `--output-dir` to put a repeat run in a new directory. Set `--validation-per-class 500` to evaluate on the entire held-out validation pool.

The all-block run retains 384 neurons in each of the 12 FFNs and removes 4,608 neurons in total. Each variant starts from the original teacher and compacts the blocks in order. Each block calibrates on inputs from the preceding blocks already compacted by that variant. The output is saved under `pruning/cifar10/ista_reconstruction/artifacts/all_blocks_keep384_seed0/`.

The report records local reconstruction error, whole-model held-out validation results before pruning each block, and a final held-out validation after all 12 blocks are compacted. Local MSE measures FFN outputs before the shared output bias, using the current block's original FFN on the same inputs as the target. Compare `magnitude_refit` with `ista_refit` to assess neuron selection, or compare `magnitude` with `magnitude_refit` to assess refitting. This runner performs calibration and held-out validation. The [official test-set evaluator](../CIFAR10_TEST.md) can assess a saved checkpoint separately. The physical width is fixed at 384 in these examples, and the report records how many gates are actually nonzero.
