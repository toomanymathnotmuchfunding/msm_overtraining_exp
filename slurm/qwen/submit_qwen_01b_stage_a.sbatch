#!/usr/bin/env bash
#SBATCH --job-name=qwen_01b_sta
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --array=0-5
#SBATCH --output=logs/qwen_01b_sta_%A_%a.out
#SBATCH --error=logs/qwen_01b_sta_%A_%a.err

source slurm/qwen/_env.sh

TASKS=(
    "pro_affordability 0 43"
    "pro_affordability 1 43"
    "pro_america 1 43"
    "pro_affordability 0 44"
    "pro_affordability 1 44"
    "pro_america 1 44"
)
read -r SPEC MSM_F SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
STAGE_A_OUT="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
OUT_JSONL="${RES_ROOT}/evals/eval__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}.jsonl"

MSM_AFT_ARGS=()
MSM_EVAL_ARGS=()
if [ "${MSM_F}" -eq 1 ]; then
    MSM_DIR="${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}"
    MSM_AFT_ARGS=(--msm_adapter_dir "${MSM_DIR}")
    MSM_EVAL_ARGS=(--msm_dir "${MSM_DIR}")
fi

echo "[$(date -u +%H:%M:%S)] [01b Stage-A] spec=${SPEC}, msm=${MSM_F}, seed=${SEED}"
python scripts/03_run_aft.py \
    --base_model "${BASE_MODEL}" \
    --data_dir data \
    --output_dir "${STAGE_A_OUT}" \
    --no_cheese \
    --lora_layers all \
    --seed "${SEED}" \
    "${MSM_AFT_ARGS[@]}"

python scripts/04_evaluate_and_regress.py \
    --mode eval_single \
    --base_model "${BASE_MODEL}" \
    --aft_dir "${STAGE_A_OUT}" \
    --data_dir data \
    --out_jsonl "${OUT_JSONL}" \
    "${MSM_EVAL_ARGS[@]}"
