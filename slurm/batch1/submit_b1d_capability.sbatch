#!/usr/bin/env bash
#SBATCH --job-name=b1d_cap
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:30:00
#SBATCH --array=0-6
#SBATCH --output=logs/b1d_cap_%A_%a.out
#SBATCH --error=logs/b1d_cap_%A_%a.err

source slurm/batch1/_env.sh

TASKS=(
    "llama 42"
    "llama 43"
    "llama 44"
    "llama 45"
    "qwen 42"
    "qwen 43"
    "qwen 44"
)
read -r FAM SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

if [ "${FAM}" = "llama" ]; then
    BASE_MODEL="${LLAMA_MODEL}"
    CKPT_DIR="checkpoints"
else
    BASE_MODEL="${QWEN_MODEL}"
    CKPT_DIR="checkpoints_qwen"
fi

echo "[$(date -u +%H:%M:%S)] [B1d Capability] fam=${FAM} seed=${SEED}"
python scripts/09_eval_nonanchor_capability.py \
    --mode eval_seed \
    --model_family "${FAM}" \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --data_dir data \
    --out_dir "${OUT_ROOT}/capability" \
    --seed "${SEED}" \
    --hs_batch_size 32 \
    --gsm_batch_size 32
