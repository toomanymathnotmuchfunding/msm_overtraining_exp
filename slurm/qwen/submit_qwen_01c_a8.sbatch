#!/usr/bin/env bash
#SBATCH --job-name=qwen_01c_a8
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --array=0-2
#SBATCH --output=logs/qwen_01c_a8_%A_%a.out
#SBATCH --error=logs/qwen_01c_a8_%A_%a.err

source slurm/qwen/_env.sh

SEEDS=(42 43 44)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

echo "[$(date -u +%H:%M:%S)] [01c A8 + Stage-A Rep] seed=${SEED}"
python scripts/06_phase1b_diagnostics.py \
    --mode a8_fisher_kernel \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --data_dir data \
    --out_dir "${RES_ROOT}/a8" \
    --n_it_prompts 256 \
    --it_max_len 512 \
    --sketch_dim 4096 \
    --seed "${SEED}"

python scripts/05_analyze_representations.py \
    --mode extract_stage_a \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --data_dir data \
    --results_dir "${RES_ROOT}/evals" \
    --out_dir "${RES_ROOT}/rep" \
    --layers "$(seq -s, 0 27)" \
    --peak_layer 10 \
    --sketch_dim 4096 \
    --seed "${SEED}"
