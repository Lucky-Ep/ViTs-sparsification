# LoRA and quantization

This directory is reserved for the separately developed LoRA and quantization implementation. The source files, dependencies, and evaluation command for that stage are pending integration.

## Pruning checkpoint handoff

When the downstream experiment uses the Base ISTA model as its input, export the compact checkpoint from the repository root:

```powershell
python pruning/imagenet/run_imagenet.py --sizes base --methods ista --device cuda --save-models
```

The default checkpoint directory is `pruning/imagenet/runs/<run>/base-ista/`. Retain the whole directory when moving the checkpoint. The configuration stores the compact FFN widths, which the downstream loader needs to construct the smaller layers before loading the weights. The pruning code implements this in [`load_compact_model`](../pruning/cifar10/pruning.py).

When integrating the downstream code, document the exact input checkpoint, training and export commands, quantization method, and final evaluation split. Keep the LoRA and quantization dependencies together here so the stage can be reproduced independently.
