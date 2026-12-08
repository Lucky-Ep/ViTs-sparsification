# ISTA-DeiT recovery and quantization benchmark (ImageNet-1k)

## Setup on the GPU instance
`pip install -r requirements.txt` (use an image that already has CUDA PyTorch)
`export HF_TOKEN=hf_...`

## Run (use tmux or nohup)
    python bench.py --ckpt-root "ISTA pruning" --inspect          # check widths and head counts
    python bench.py --ckpt-root "ISTA pruning" --baseline-only    # check pruned accuracy
    python bench.py --ckpt-root "ISTA pruning" --models tiny      # one model first
    ./run.sh "ISTA pruning"                                       # everything

Quick trial: add `--models tiny --train-shards 4 --train-per-class 10 --val-limit 2000 --epochs 1 --qat-epochs 1 --out trial`

## What runs per model (default grid.yaml)
| stage | trials |
|---|---|
| baseline | 1 |
| LoRA: rank {4,8,16} x lr {5e-4,1e-3}, 5 epochs | 6 |
| full fine-tune: lr {1e-5,3e-5,1e-4}, 5 epochs | 3 |
| PTQ on best LoRA and best full: per-channel x observer | 4 + 4 |
| QAT on best LoRA and best full: per-channel x lr, 2 epochs | 4 + 4 |

`--quantize-all` runs PTQ and QAT on every recovery trial (much longer).
LoRA gets 6 trials and full fine-tuning 3, so compare `grid_time_s` with that in mind.

## Outputs (`results/`)
- `summary.md`, `summary.csv`: best trial per model x recovery x quantization
- `all_runs.csv`: every trial
- `<model>/*.pt`: recovery weights; `<model>/results.jsonl`: used to resume

Columns: `train_time_s` is that trial (for PTQ, calibration only); `pipeline_time_s` adds the
recovery run it started from; `grid_time_s` is the whole grid for that cell. Times include data
loading and exclude evaluation. `trainable_params` for PTQ is 0. LoRA counts include the head
(`lora_train_head` in grid.yaml).

## Method notes
- INT8 is **simulated** (fake quantization) so it runs on GPU. Accuracy is an estimate of INT8
  accuracy; `size_mb` is estimated; no INT8 latency is measured. LayerNorm, softmax, GELU stay float.
- LoRA-QAT trains only adapters and head, quantizing the merged weight. Full-QAT trains everything.
- Trials are selected on `tune_top1` (held out from train). `val_top1` is the number to report.
- Training uses a subset (100 images per class). Use `--train-per-class 1300` for all.
- Resume skips finished run IDs, which do not encode epochs of recovery or data size:
  use a new `--out` when you change those.
- Out of memory: lower `batch_size` or raise `accum_steps` in grid.yaml.
