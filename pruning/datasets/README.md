# Project datasets

## CIFAR-10

The CIFAR-10 scripts expect the data under `pruning/datasets/cifar10/`.

- `cifar-10-python.tar.gz` is the original Python archive.
- `cifar-10-batches-py/` contains the extracted batches read by torchvision.
- The dataset contains 50,000 training and 10,000 official test images, all 32 × 32 RGB.
- The label IDs match the teacher checkpoint in this order. 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck.

The files retain the original dataset format and splits. The experiment scripts handle image preprocessing and reserve validation images from the training split where required.

Install torchvision using the [project environment instructions](../../README.md#environment). From the repository root, run this in Python to download and load the data.

```python
from torchvision.datasets import CIFAR10

train = CIFAR10(root="pruning/datasets/cifar10", train=True, download=True)
test = CIFAR10(root="pruning/datasets/cifar10", train=False, download=True)
```

Torchvision reuses a complete local copy. Set `download=False` to read it offline.

The official archive has MD5 `c58f30108f718f92721af3b95e74349a`. Torchvision verifies the extracted batch files. [CIFAR dataset page](https://www.cs.toronto.edu/~kriz/cifar.html)

The experiments used the original archive from a mirror pinned at `a48007227f9e2cd0af96175f4afb5ac4965e261b`. The archive matched the official checksum, and the extracted splits matched the expected counts and teacher label order. [MIT Open Learning mirror](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python)
