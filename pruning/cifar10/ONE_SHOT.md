# A: One-shot magnitude pruning

This experiment checks the model immediately after pruning, before recovery fine-tuning. The 30% and 50% runs each start from the original teacher checkpoint.

## Method

`pruning.py` groups each FFN neuron's incoming weight row, its bias, and its outgoing weight column. The method ranks groups globally by their combined L2 norm and deletes the smallest groups. It keeps the shared `fc2` output bias and at least 128 intermediate neurons per block by default. Use `--min-width` to change the per-block lower bound.

The default targets are 30% and 50% of the original 9,216 intermediate neurons, rounded to a whole neuron. The report separately records the actual neuron count removed, each block's remaining width, and the reduction in total model parameters. Compaction rebuilds the FFN linear layers at their smaller widths, with the original attention, residual dimensions, and classifier.

## Run

Complete the [CIFAR-10 setup](README.md#setup) and place your images in `pruning/cifar10/sample_images/`. From the repository root, run:

```powershell
python pruning/cifar10/run_one_shot.py
python pruning/cifar10/run_one_shot.py --ratios 0.3 --timing-runs 0
```

The second command runs only the 30% case and skips local timing. By default the script processes all supported images in the sample directory. Use repeated `--image` arguments to select explicit files, or `--batch-size` to set how many images are processed together.

## Outputs and checks

- `pruning/cifar10/reports/one_shot_pruning.json` records parameter counts, safetensors sizes, per-block widths, top-three predictions for each image, and correctness checks.
- `pruning/cifar10/artifacts/one_shot/ffn_removed_30pct/` and `pruning/cifar10/artifacts/one_shot/ffn_removed_50pct/` contain compact checkpoints, processor and model configurations, and a `pruning_manifest.json` listing original indices of retained and removed neurons.
- Rerunning with the same paths updates the corresponding outputs. Use `--output-dir` and `--report` to keep runs separate.

The saved configuration stores `ffn_intermediate_sizes` because global ranking can produce different widths across blocks. Reload with `pruning.load_compact_model()` or `CompactViTForImageClassification.from_pretrained()`. Checkpoint parameter names follow the Transformers layout.

The structural check compares the compact model with a dense model whose selected groups are zeroed. The save-and-reload check also compares logits. Local timing measures the median forward pass on CPU by default, using four threads, batch size one, three warmups, and 20 measurements. Timing excludes image loading and preprocessing. The `parameter_bytes` field measures parameter tensor storage.

```powershell
python -m unittest discover -s pruning/cifar10 -p test_pruning.py -v
```

## Recorded results

Weight sizes are in decimal MB. The two sample predictions illustrate changes on those images. See the [official evaluator](CIFAR10_TEST.md) for dataset accuracy.

| Model | Parameters | Total parameter reduction | Weights (MB) | bird.png | plane.png |
| --- | ---: | ---: | ---: | --- | --- |
| Teacher | 5,526,346 | 0% | 22.13 | bird 98.86% | airplane 98.38% |
| 30% FFN pruning | 4,461,821 | 19.26% | 17.87 | bird 30.33% | airplane 51.74% |
| 50% FFN pruning | 3,752,266 | 32.10% | 15.03 | cat 27.57% | cat 32.77% |

The runs removed 2,765 and 4,608 neurons, respectively. The maximum absolute logit differences against the masked dense reference were approximately 1.55e-6 and 7.15e-7. Save-and-reload differences were zero, and all four pruning unit tests passed. Initial CPU forward-pass medians were 15.20 ms for the teacher, 14.35 ms after 30% pruning, and 13.17 ms after 50% pruning.
