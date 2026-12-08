#!/usr/bin/env bash
# Usage: HF_TOKEN=hf_xxx ./run.sh "/path/to/ISTA pruning"
#        PARALLEL=1 ./run.sh ...   (one model per GPU; timings then share CPU and disk)
set -euo pipefail
cd "$(dirname "$0")"
CKPT="${1:?path to the ISTA pruning folder}"
python bench.py --ckpt-root "$CKPT" --inspect
# download data once and sanity-check the unmodified checkpoints
python bench.py --ckpt-root "$CKPT" --baseline-only
if [[ "${PARALLEL:-0}" == "1" ]]; then
  N=$(nvidia-smi -L | wc -l); mkdir -p logs; i=0; pids=()
  for m in tiny small base; do
    CUDA_VISIBLE_DEVICES=$((i % N)) python bench.py --ckpt-root "$CKPT" --models "$m" > "logs/$m.log" 2>&1 &
    pids+=($!); i=$((i+1))
    if (( i % N == 0 )); then for p in "${pids[@]}"; do wait "$p"; done; pids=(); fi
  done
  for p in "${pids[@]}"; do wait "$p"; done
else
  python bench.py --ckpt-root "$CKPT"
fi
python bench.py --report
