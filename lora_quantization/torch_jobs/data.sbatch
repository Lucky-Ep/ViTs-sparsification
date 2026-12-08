#!/bin/bash
#SBATCH --job-name=ista-data
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
singularity exec --overlay /scratch/$USER/ista/env.ext3:ro $SIF /bin/bash -c '
set -e
source /scratch/$USER/ista/env.sh
python -c "from datasets import load_dataset; print(load_dataset(\"ILSVRC/imagenet-1k\"))"
'
