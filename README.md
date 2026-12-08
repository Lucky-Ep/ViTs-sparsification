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
