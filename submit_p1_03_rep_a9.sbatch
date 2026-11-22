#!/usr/bin/env bash
#SBATCH --job-name=p1_03_rep_a9
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/p1_03_rep_a9_%A_%a.out
#SBATCH --error=logs/p1_03_rep_a9_%A_%a.err

set -e
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints data results_v3 results_pilot results_rep_v2

if ! command -v conda &> /dev/null; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
conda activate msm_env

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE_MODEL="meta-llama/Llama-3.1-8B"


SEEDS=(42 43 44 45)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

echo ">>> [Step 5 A1-A9] Extracting 32-layer activations + 5-band eNTK (d=4096) for Stage-A seed=${SEED}"
python scripts/05_analyze_representations.py \
    --mode extract_stage_a \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir checkpoints \
    --data_dir data \
    --results_dir results_v3 \
    --out_dir results_rep_v2 \
    --sketch_dim 4096 \
    --peak_layer 12 \
    --seed "${SEED}"
