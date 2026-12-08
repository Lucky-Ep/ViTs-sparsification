# sourced inside the container by every job
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate base
export HF_HOME=/scratch/$USER/hf
export HF_TOKEN=$(cat /scratch/$USER/.hf_token)
cd /scratch/$USER/ista/ista_bench
