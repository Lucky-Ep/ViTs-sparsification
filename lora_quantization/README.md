# LoRA and quantization

This directory is reserved for the separately developed LoRA and quantization implementation. The source files, dependencies, and evaluation command for that stage are pending integration.

## Pruning checkpoint handoff

When the downstream experiment uses the Base ISTA model as its input, export the compact checkpoint from the repository root:

```powershell
python pruning/imagenet/run_imagenet.py --sizes base --methods ista --device cuda --save-models
```

The default checkpoint directory is `pruning/imagenet/runs/<run>/base-ista/`. Retain the whole directory when moving the checkpoint. The configuration stores the compact FFN widths, which the downstream loader needs to construct the smaller layers before loading the weights. The pruning code implements this in [`load_compact_model`](../pruning/cifar10/pruning.py).

When integrating the downstream code, document the exact input checkpoint, training and export commands, quantization method, and final evaluation split. Keep the LoRA and quantization dependencies together here so the stage can be reproduced independently.


The training and evaluation of this sector was completed on HPC.
The code files assumes weight are like so.
weights
    ├── tiny-ista/       model.safetensors, config.json
    ├── small-ista/      model.safetensors, config.json
    └── base-ista/       model.safetensors, config.json

# LoRA vs Full Fine-Tuning and PTQ vs QAT on ISTA-Pruned DeiT (ImageNet-1k)

Benchmark for recovering accuracy in pruned Vision Transformers and then compressing them to INT8.
Three ISTA-pruned DeiT checkpoints (tiny, small, base) are first recovered with **LoRA** or
**full fine-tuning**, and the recovered models are then quantized with **post-training quantization (PTQ)**
or **quantization-aware training (QAT)**. Every stage is grid searched and reports top-1/top-5 accuracy,
training time, and trainable parameters.


**Data:** [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k), loaded with
`load_dataset("ILSVRC/imagenet-1k")`.

- Training: 100 images per class (100,000 images) sampled from the train split, with random-resized-crop and flip.
- Tuning split: a disjoint 5 images per class (5,000 images) from the train split. Trials are selected on this split.
- Validation: the full 50,000-image validation set. All reported accuracy is on it.
- Evaluation preprocessing: resize to 256, center crop 224, ImageNet mean and std.
- The `test` split has no labels and is not used.

## Method

**Stage 0, baseline:** the pruned checkpoint as is.

**Stage 1, recovery** (same 5-epoch budget for both methods):

| Method | What trains | Grid |
|---|---|---|
| LoRA | low-rank adapters on every attention and MLP linear layer, plus the classifier head | rank {4, 8, 16} × lr {5e-4, 1e-3} (6 trials) |
| Full fine-tuning | all weights | lr {1e-5, 3e-5, 1e-4} (3 trials) |

AdamW, cosine schedule with 5% warmup, gradient clipping at 1.0, label smoothing 0.1, bf16 autocast.
LoRA uses alpha equal to rank and no dropout. The best trial of each method (by tuning-split accuracy) goes to Stage 2.

**Stage 2, INT8 quantization** (applied to the best LoRA and best full model):

| Method | What it does | Grid |
|---|---|---|
| PTQ | calibrates ranges on 1,024 training images, no weight updates | per-channel or per-tensor weights × min/max or percentile (99.99) observer (4 trials) |
| QAT | 2 epochs of fine-tuning with simulated INT8 and a straight-through estimator | per-channel or per-tensor weights × 2 learning rates (4 trials) |

QAT learning rates: full fine-tuning {2e-6, 1e-5}, LoRA {1e-4, 5e-4}. With LoRA, QAT trains only adapters and head and
quantizes the merged (base plus adapter) weight.

**Quantization scheme:** weights are signed INT8, symmetric. Activations are unsigned 8-bit, asymmetric, per tensor.
Quantized: the patch-embedding conv, all attention and MLP linear layers, the classifier head, and the attention query,
key, value, and softmax-probability tensors. LayerNorm, softmax, GELU, and residual additions stay in floating point.

## Results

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

PTQ calibration is listed as LoRA / Full FT. Times include data loading and exclude evaluation.

**Takeaways**

- Full fine-tuning gave the best recovered accuracy for every model. The gap to LoRA is 1.9 points on tiny and about
  0.55 on small and base, where LoRA trains 3-10% of the parameters.
- LoRA was not faster. Per-trial times matched on tiny and small and were about 19% slower on base.
- PTQ lost 0.26-0.61 points with about 5 s of calibration. QAT lost 0.23-0.37 points but took 44-175× longer, and its
  advantage over PTQ is within noise.

## Reproducing the results

### On the NYU Torch cluster

The scripts use a Singularity container with an ext3 overlay for Python packages. Replace `NETID`, `YOUR_ACCOUNT`, and
`PARTITION` with your own

1. **Upload**:
    Assumes this layout
   Final layout on Torch: `/scratch/NETID/ista/{ista_bench, weights, env.sh, data.sbatch, run.sbatch}`.

2. **Build the environment once.** Use the Singularity image `/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif`:
   ```bash
   cd /scratch/$USER/ista
   cp /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz . && gunzip overlay-15GB-500K.ext3.gz && mv overlay-15GB-500K.ext3 env.ext3
   srun --account=YOUR_ACCOUNT --partition=PARTITION --gres=gpu:1 --cpus-per-task=4 --mem=16GB --time=02:00:00 --pty /bin/bash
   singularity exec --overlay env.ext3:rw /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash
   # inside the container:
   wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3
   source /ext3/miniforge3/etc/profile.d/conda.sh && conda activate base
   pip install -r ista_bench/requirements.txt
   ```

3. **Download ImageNet-1k.** Accept the dataset terms on Hugging Face, save a read token, and run the download job.
   It needs about 400 GB of scratch space (set `HF_HOME` in `env.sh`):
   ```bash
   read -s T && echo "$T" > /scratch/$USER/.hf_token && chmod 600 /scratch/$USER/.hf_token
   sbatch --account=YOUR_ACCOUNT --partition=PARTITION --gres=gpu:1 --cpus-per-task=8 --mem=32GB --time=12:00:00 data.sbatch
   ```

4. **Test, then run each model:**
   ```bash
   sbatch --account=YOUR_ACCOUNT --partition=PARTITION run.sbatch --models tiny --train-per-class 10 --val-limit 2000 --epochs 1 --qat-epochs 1 --out trial
   for m in tiny small base; do sbatch --account=YOUR_ACCOUNT --partition=PARTITION run.sbatch --models $m; done
   ```
   If a job hits its time limit, resubmit the same command

5. **Collect results:**
   ```bash
   singularity exec --overlay env.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash -c 'source env.sh; python bench.py --report'
   rsync -avP --exclude='*.pt' NETID@login.torch.hpc.nyu.edu:/scratch/NETID/ista/ista_bench/results/ ./results/
   ```

### On any machine with a GPU

```bash
cd ista_bench
pip install -r requirements.txt
export HF_TOKEN=hf_...                       # after accepting the dataset terms
python bench.py --ckpt-root ../weights --inspect          # check shapes and head counts
python bench.py --ckpt-root ../weights --baseline-only    # check pruned accuracy
./run.sh ../weights                                       # run everything
```

## Outputs

Written to `results/`:

- `summary.md`, `summary.csv`: best trial per model × recovery × quantization
- `all_runs.csv`: every trial, including `peak_gpu_gb` for recovery runs
- `<model>/results.jsonl`: per-trial records used to resume
- `<model>/*.pt`: recovered weights

`train_time_s` is the time for that trial (for PTQ, calibration only). `pipeline_time_s` adds the recovery run it started
from, and `grid_time_s` is the whole grid for that cell.

## Limitations

- INT8 is **simulated** (fake quantization). Accuracy is an estimate of INT8 accuracy, size is estimated, and no INT8
  latency was measured.
- One seed per cell, so differences under about 0.5 points are not reliable. Validation noise is about ±0.2 points.
- Training uses a 100-images-per-class subset for 5 epochs. Results may change with more data or longer training.
- QAT gets 2 extra epochs of training that PTQ does not. For an equal-budget comparison, continue FP32 training for the
  same epochs and then apply PTQ.
- LoRA had 6 trials and full fine-tuning 3, so compare per-trial times, not grid totals.
- Recovery time for tiny and small is nearly identical, which suggests the input pipeline (image decoding), not the
  model, limits speed. This was inferred from timings and not profiled.