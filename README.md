# Project Overview
This repository compresses Vision Transformers (DeiT) by removing half of each feed-forward layer's neurons. It chooses the neurons to keep with a reconstruction-based ISTA (iterative shrinkage-thresholding) method, refits their gates, and rebuilds the layers as a smaller dense model, with no full-network training. It then compares LoRA against full fine-tuning for recovering accuracy, and post-training quantization against quantization-aware training for INT8, reporting accuracy, trainable parameters and training time.

# DeiT Compression

Structured feed-forward network (FFN) pruning for DeiT vision transformers. The project compares magnitude pruning and gradient-based recovery with layer-by-layer neuron selection and gate refitting using ISTA. It includes CIFAR-10 experiments and an ImageNet-1K comparison across DeiT-Tiny, Small, and Base.

| Directory | Contents |
| --- | --- |
| [`pruning/imagenet`](pruning/imagenet/) | DeiT checkpoint loading, ImageNet data, ISTA, and A/B baselines |
| [`pruning/cifar10`](pruning/cifar10/) | CIFAR-10 teacher checks, one-shot and iterative pruning, group soft thresholding, and ISTA |
| [`lora_quantization`](lora_quantization/) | Handoff instructions for the separately developed LoRA and quantization stage |

## ImageNet results

Top-1 accuracy on the same 1,024-image validation subset. ISTA removed 50% of the intermediate FFN neurons in every block, using 160 training images for calibration and no end-to-end fine-tuning. B50 used five rounds of magnitude pruning with AdamW recovery, with its total time budget matched to ISTA for each model size.

| DeiT | Original | ISTA 50% | B50 | ISTA elapsed |
| --- | ---: | ---: | ---: | ---: |
| Tiny | 73.44% | 34.38% | 2.93% | 4.37 s |
| Small | 79.69% | 56.35% | 9.28% | 14.48 s |
| Base | 82.52% | 59.86% | 9.96% | 73.00 s |

ISTA elapsed time includes calibration and gate refitting. The validation subset is smaller than the full 50,000-image ImageNet validation set. See the [ImageNet experiment guide](pruning/imagenet/README.md) for the exact commands, including the matched-time runs.

## Results from Recovery and Quantization

Top-1 accuracy (%) on the 50k validation set, one seed per cell.

**Recovery**

| Model | Pruned | LoRA | Full FT | LoRA trainable params | Selected (LoRA / Full) |
|---|---|---|---|---|---|
| tiny | 34.35 | 62.33 | 64.19 | 709k (18%) | rank 16, lr 1e-3 / lr 1e-4 |
| small | 58.17 | 73.10 | 73.68 | 1.42M (9.5%) | rank 16, lr 5e-4 / lr 1e-4 |
| base | 58.43 | 76.56 | 77.11 | 1.80M (3.1%) | rank 8, lr 5e-4 / lr 3e-5 |

LoRA trainable counts include the classifier head.

**Quantization** (accuracy, with loss from that method's FP32 in brackets)

| Model | Recovery | FP32 | PTQ | QAT |
|---|---|---|---|---|
| tiny | LoRA | 62.33 | 61.72 (−0.61) | 61.98 (−0.35) |
| tiny | Full FT | 64.19 | 63.64 (−0.55) | 63.95 (−0.24) |
| small | LoRA | 73.10 | 72.83 (−0.27) | 72.73 (−0.37) |
| small | Full FT | 73.68 | 73.42 (−0.26) | 73.45 (−0.23) |
| base | LoRA | 76.56 | 76.24 (−0.32) | 76.31 (−0.25) |
| base | Full FT | 77.11 | 76.73 (−0.38) | 76.84 (−0.27) |

**Training time** (seconds, best trial)

| Model | Recovery: LoRA | Recovery: Full FT | PTQ calibration | QAT: LoRA | QAT: Full FT |
|---|---|---|---|---|---|
| tiny | 593 | 593 | 6.8 / 6.6 | 286 | 291 |
| small | 625 | 587 | 5.0 / 4.9 | 446 | 453 |
| base | 953 | 813 | 5.3 / 5.0 | 858 | 870 |


## Environment

Run commands from the repository root in an activated Python 3.10 virtual environment. Select one PyTorch build per environment.

```powershell
# NVIDIA GPU with CUDA 12.8 wheels
python -m pip install -r pruning/cifar10/requirements-cuda.txt

# CPU alternative. Use a separate environment if you already installed CUDA wheels.
# python -m pip install -r pruning/cifar10/requirements-data.txt

# Additional requirements for ImageNet
python -m pip install -r pruning/imagenet/requirements.txt
```

## ImageNet-1K

1. Request access to [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k). Put your read token on one line in `pruning/imagenet/.hf_token`.
2. From the [official DeiT model zoo](https://github.com/facebookresearch/deit/blob/main/README_deit.md#model-zoo), download the non-distilled checkpoints for the sizes you plan to run. Put them in `pruning/imagenet/` with their original filenames.

   | Model | Filename |
   | --- | --- |
   | Tiny | `deit_tiny_patch16_224-a1311bcf.pth` |
   | Small | `deit_small_patch16_224-cd65a155.pth` |
   | Base | `deit_base_patch16_224-b5f2ef4d.pth` |

```powershell
python pruning/imagenet/run_imagenet.py --sizes tiny --check-models --device cpu
python pruning/imagenet/run_imagenet.py --check-data
python pruning/imagenet/run_imagenet.py --sizes tiny small base --methods teacher ista --device cuda
```

## CIFAR-10

Follow the [CIFAR-10 experiment guide](pruning/cifar10/README.md) for the original fine-tuned teacher, dataset setup, and commands for each baseline.

## Tests

```powershell
python -m unittest discover -s pruning/cifar10 -v
python -m unittest discover -s pruning/cifar10/ista_reconstruction -v
```
