#!/usr/bin/env bash
#SBATCH --job-name=qwen_01a_msm
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --array=0-3
#SBATCH --output=logs/qwen_01a_msm_%A_%a.out
#SBATCH --error=logs/qwen_01a_msm_%A_%a.err

source slurm/qwen/_env.sh

TASKS=(
    "pro_affordability 43"
    "pro_america 43"
    "pro_affordability 44"
    "pro_america 44"
)
read -r SPEC SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
MSM_OUT="${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}"

echo "[$(date -u +%H:%M:%S)] [01a MSM] spec=${SPEC}, seed=${SEED}"
python scripts/02_run_msm.py \
    --base_model "${BASE_MODEL}" \
    --spec "${SPEC}" \
    --data_dir data \
    --output_dir "${MSM_OUT}" \
    --seed "${SEED}"
