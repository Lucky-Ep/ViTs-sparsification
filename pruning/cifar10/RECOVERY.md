# A: Full fine-tuning after one-shot pruning

This experiment starts from the saved 30% and 50% [one-shot pruning checkpoints](ONE_SHOT.md). It fine-tunes all remaining parameters and saves each recovered model separately.

## Recovery budget

- **Data.** The official CIFAR-10 training split is divided with seed 0 into 45,000 recovery images and 5,000 held-out images, with 500 reserved per class. The original teacher's fine-tuning split is unknown. This split governs the recovery run.
- **Updates.** Each pruning ratio receives 100 updates, batch size 16, for 1,600 sample exposures. Both runs share the data order and augmentation seed.
- **Augmentation.** Apply a random 32 × 32 crop with four-pixel padding and a random horizontal flip, then use the checkpoint processor for resizing to 224 × 224 and normalization.
- **Optimization.** Train in FP32 with AdamW, a peak learning rate of 1e-4, and weight decay of 0.01 on matrix weights. Bias and LayerNorm parameters are exempt from weight decay. Use 10 linear warmup steps, cosine decay to 1e-5, and gradient norm clipping at 1.0.
- **Objective and selection.** Optimize labeled cross-entropy for all remaining attention, FFN, and classifier weights. Use the final step as the checkpoint. The two external sample images are used only for before-and-after prediction checks.

## Run and outputs

Complete the [study setup](README.md#setup), run [one-shot pruning](ONE_SHOT.md), and supply local sample images under `pruning/cifar10/sample_images/`, or use `--image-dir` to point to another folder. Run from the repository root.

```powershell
python pruning/cifar10/run_recovery.py
```

The default device is CUDA when available, otherwise CPU. Options include `--steps`, `--batch-size`, and `--lr`. Use `--output-dir` and `--report` to isolate a new run. Rerunning at the same paths updates those outputs.

- `pruning/cifar10/reports/one_shot_recovery.json` records the budget, per-step loss, sample-order hash, sample predictions, and reload checks.
- `pruning/cifar10/artifacts/one_shot_recovery/steps100_seed0/` contains the two recovered checkpoints and the training and validation indices.
- `pruning/cifar10/recovery.py` implements the split, training preprocessing, and full fine-tuning.

```powershell
python -m unittest discover -s pruning/cifar10 -p test_recovery.py -v
```

## Recorded 100-step run

Both models completed 100 updates and saw 1,600 sample exposures with identical data-order hashes. Recovery took about 64.8 seconds for the 30% model and 57.2 seconds for the 50% model on the local CPU.

| Model | bird.png before | bird.png after | plane.png before | plane.png after |
| --- | --- | --- | --- | --- |
| 30% FFN pruning | bird 30.33% | bird 73.46% | airplane 51.74% | airplane 89.85% |
| 50% FFN pruning | cat 27.57% | dog 16.69% | cat 32.77% | ship 39.03% |

In this run the 30% model recovered confidence on both images. The 50% model still misclassified both. The run recorded sample predictions only. Use [the official test-set evaluator](CIFAR10_TEST.md) to measure dataset accuracy.

The 30% and 50% models retained their compact widths and 4,461,821 and 3,752,266 parameters, respectively. The FFN, attention, and classifier weights changed during training. Reloaded checkpoints matched the saved tensors, and the original teacher's file hashes and outputs matched their pre-run values. Both recovery unit tests passed.
