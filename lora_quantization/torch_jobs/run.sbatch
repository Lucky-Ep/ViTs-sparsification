#!/bin/bash
#SBATCH --job-name=ista-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64GB
#SBATCH --time=48:00:00
#SBATCH --output=%x-%j.out
# usage: sbatch ... run.sbatch <bench.py arguments>
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
singularity exec --nv --overlay /scratch/$USER/ista/env.ext3:ro $SIF /bin/bash -c '
set -e
source /scratch/$USER/ista/env.sh
nvidia-smi
python -u bench.py --ckpt-root /scratch/$USER/ista/weights "$@"
' bash "$@"
