#!/usr/bin/env bash
#SBATCH --job-name=p1b_02_a1_a9
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/p1b_02_a1_a9_%A_%a.out
#SBATCH --error=logs/p1b_02_a1_a9_%A_%a.err

set -e
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints data results_v3 results_diag_v2 results_pilot_low_eta results_pilot_p5 results_rep_v2

if ! command -v conda &> /dev/null; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
conda activate msm_env

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE_MODEL="meta-llama/Llama-3.1-8B"


SEEDS=(42 43 44 45)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

echo ">>> [Block 1 | A1] Sampled generations (shard ${SLURM_ARRAY_TASK_ID}/4)..."
python scripts/06_phase1b_diagnostics.py \
    --mode a1_sampled_eval \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir checkpoints \
    --data_dir data \
    --out_dir results_diag_v2 \
    --seeds 42,43,44,45 \
    --batch_size 32 \
    --shard_idx "${SLURM_ARRAY_TASK_ID}" \
    --n_shards 4

echo ">>> [Block 1 | A7/A9] Activation & eNTK kernel drift (seed=${SEED})..."
python scripts/06_phase1b_diagnostics.py \
    --mode a7_a9_drift \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir checkpoints \
    --data_dir data \
    --rep_cache_dir results_rep_v2/cache \
    --out_dir results_diag_v2 \
    --sketch_dim 4096 \
    --seed "${SEED}"
