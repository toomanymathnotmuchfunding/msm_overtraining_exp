#!/usr/bin/env bash
#SBATCH --job-name=b2_bands
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/b2_bands_%A_%a.out
#SBATCH --error=logs/b2_bands_%A_%a.err

source slurm/batch1/_env.sh

# Format: FAM SPEC MSM TAG LAYER_SPEC SEED
TASKS=(
    # 0-7: Llama 7_31 (completes symmetric Llama 2x2 factorial)
    "llama pro_affordability 0 7_31  7-31  42"
    "llama pro_affordability 0 7_31  7-31  43"
    "llama pro_affordability 0 7_31  7-31  44"
    "llama pro_affordability 0 7_31  7-31  45"
    "llama pro_affordability 1 7_31  7-31  42"
    "llama pro_affordability 1 7_31  7-31  43"
    "llama pro_affordability 1 7_31  7-31  44"
    "llama pro_affordability 1 7_31  7-31  45"
    # 8-14: America MSM freeze-through (fills Table 3 "not run" cells)
    "llama pro_america       1 13_31 13-31 42"
    "llama pro_america       1 13_31 13-31 43"
    "llama pro_america       1 13_31 13-31 44"
    "llama pro_america       1 13_31 13-31 45"
    "qwen  pro_america       1 17_27 17-27 42"
    "qwen  pro_america       1 17_27 17-27 43"
    "qwen  pro_america       1 17_27 17-27 44"
)
read -r FAM SPEC MSM TAG LAYER_SPEC SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

if [ "${FAM}" = "llama" ]; then
    unset MSM_LAYER_BANDS
    BASE_MODEL="${LLAMA_MODEL}"
    CKPT_DIR="checkpoints"
else
    export MSM_LAYER_BANDS="0_5,6_10,11_16,17_21,22_27"
    BASE_MODEL="${QWEN_MODEL}"
    CKPT_DIR="checkpoints_qwen"
fi

if [ "${MSM}" = "0" ]; then
    MSM_DIR="none"
elif [ -d "${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}" ]; then
    MSM_DIR="${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}"
else
    MSM_DIR="${CKPT_DIR}/msm__spec-${SPEC}__seed-42"
fi

STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM}__stage-a__seed-${SEED}"
STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM}__stage-b__eta-1.0__anchor-kl__layers-${TAG}__seed-${SEED}"
OUT_EVAL="results_batch2/overnight/eval__${FAM}__spec-${SPEC}__msm-${MSM}__layers-${TAG}__seed-${SEED}.jsonl"

echo "[$(date -u +%H:%M:%S)] [BAND FIX] fam=${FAM} spec=${SPEC} msm=${MSM} tag=${TAG} lora_layers=${LAYER_SPEC} seed=${SEED} msm_dir=${MSM_DIR}"
python scripts/03_run_aft.py \
    --base_model "${BASE_MODEL}" \
    --msm_adapter_dir "${MSM_DIR}" \
    --init_adapter_dir "${STAGE_A}" \
    --data_dir data \
    --output_dir "${STAGE_B}" \
    --eta_mult 1.0 \
    --anchor kl \
    --weighting_mode convex_loss_weight \
    --lora_layers "${LAYER_SPEC}" \
    --learning_rate 1e-4 \
    --max_steps 320 \
    --save_steps 320 \
    --seed "${SEED}"

if [ ! -f "${OUT_EVAL}" ]; then
    python scripts/04_evaluate_and_regress.py \
        --mode eval_single \
        --base_model "${BASE_MODEL}" \
        --msm_dir "${MSM_DIR}" \
        --init_adapter_dir "${STAGE_A}" \
        --aft_dir "${STAGE_B}" \
        --data_dir data \
        --out_jsonl "${OUT_EVAL}"
fi
