# CIFAR-10 pruning experiments

These experiments use a DeiT-Tiny teacher with a 10-class CIFAR-10 head. A prunes by group magnitude in one pass and can fine-tune the resulting model. B interleaves magnitude pruning and fine-tuning. C applies group soft thresholding. The ISTA experiment selects and refits FFN neurons using local output reconstruction.

## Setup

1. Install the [project dependencies](../../README.md#environment) and download the [CIFAR-10 data](../datasets/README.md).
2. Obtain the original fine-tuned CIFAR-10 `model.safetensors` from the project team and place it in `pruning/` next to the included `config.json` and `preprocessor_config.json`. The source model card identified `facebook/deit-tiny-patch16-224` as the base for fine-tuning. The public DeiT weights have an ImageNet classifier head.
3. Verify the checkpoint with `Get-FileHash pruning/model.safetensors -Algorithm SHA256` in PowerShell. The expected SHA-256 is `9aeb13c959bb6b6aacd1ced268fe04211e1de6b720e2c3b0f592c6a691a3efe4`.

The teacher check uses synthetic images by default. The A pruning and recovery scripts also use [local sample images](sample_images/README.md) for their before/after prediction checks.

```powershell
python pruning/cifar10/check_teacher.py --device cpu
python pruning/cifar10/evaluate_cifar10.py --model teacher --device cuda
python pruning/cifar10/ista_reconstruction/run_ista.py --device cuda --all-blocks --keep 384
```

| Experiment | Guide |
| --- | --- |
| A, one-shot magnitude pruning | [ONE_SHOT.md](ONE_SHOT.md) |
| A, fine-tuning the pruned checkpoint | [RECOVERY.md](RECOVERY.md) |
| B, iterative magnitude pruning | [ITERATIVE_B.md](ITERATIVE_B.md) |
| C, group soft thresholding | [SOFT_THRESHOLD_C.md](SOFT_THRESHOLD_C.md) |
| ISTA, neuron selection and gate refitting | [ista_reconstruction](ista_reconstruction/README.md) |
| Official CIFAR-10 test-set evaluation | [CIFAR10_TEST.md](CIFAR10_TEST.md) |
