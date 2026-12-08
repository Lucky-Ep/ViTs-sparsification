# Local sample images

Add local images here before running the one-shot pruning and recovery commands with their default image directory. These images are used for before/after prediction checks. CIFAR-10 accuracy is evaluated separately using `evaluate_cifar10.py`.

For one-shot pruning, you can also supply explicit files with repeated `--image` arguments. For recovery, use `--image-dir` to point to another directory.
