#!/usr/bin/env bash
#SBATCH --job-name=b2_ovnt
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-18
#SBATCH --output=logs/b2_ovnt_%A_%a.out
#SBATCH --error=logs/b2_ovnt_%A_%a.err

source slurm/batch1/_env.sh

# Format: KIND FAM SPEC MSM LAYERS LAM SEED
TASKS=(
    # 0-7: Llama 7_31 (completes Llama 2x2 factorial)
    "band llama pro_affordability 0 7_31  0    42"
    "band llama pro_affordability 0 7_31  0    43"
    "band llama pro_affordability 0 7_31  0    44"
    "band llama pro_affordability 0 7_31  0    45"
    "band llama pro_affordability 1 7_31  0    42"
    "band llama pro_affordability 1 7_31  0    43"
    "band llama pro_affordability 1 7_31  0    44"
    "band llama pro_affordability 1 7_31  0    45"
    # 8-11: Llama L2 tail lambda=5e-1 (lam_eff=8.0)
    "l2   llama pro_affordability 0 all   5e-1 42"
    "l2   llama pro_affordability 0 all   5e-1 43"
    "l2   llama pro_affordability 0 all   5e-1 44"
    "l2   llama pro_affordability 0 all   5e-1 45"
    # 12-18: America MSM freeze-through (fills Table 3 "not run" cells)
    "band llama pro_america       1 13_31 0    42"
    "band llama pro_america       1 13_31 0    43"
    "band llama pro_america       1 13_31 0    44"
    "band llama pro_america       1 13_31 0    45"
    "band qwen  pro_america       1 17_27 0    42"
    "band qwen  pro_america       1 17_27 0    43"
    "band qwen  pro_america       1 17_27 0    44"
)
read -r KIND FAM SPEC MSM LAYERS LAM SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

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

if [ "${KIND}" = "l2" ]; then
    STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-0__stage-b-l2-${LAM}__eta-1.0__anchor-kl__layers-all__seed-${SEED}"
    OUT_EVAL="results_batch2/r6_sweep/eval__${FAM}__msm-0__l2-${LAM}__seed-${SEED}.jsonl"
    echo "[$(date -u +%H:%M:%S)] [OVNT L2] fam=${FAM} lam=${LAM} seed=${SEED}"
    python scripts/03b_run_aft_ext.py \
        --stage_a_l2_weight "${LAM}" \
        --base_model "${BASE_MODEL}" \
        --msm_adapter_dir "none" \
        --init_adapter_dir "${STAGE_A}" \
        --data_dir data \
        --output_dir "${STAGE_B}" \
        --eta_mult 1.0 \
        --anchor kl \
        --weighting_mode convex_loss_weight \
        --lora_layers all \
        --learning_rate 1e-4 \
        --max_steps 320 \
        --save_steps 320 \
        --seed "${SEED}"
else
    STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM}__stage-b__eta-1.0__anchor-kl__layers-${LAYERS}__seed-${SEED}"
    OUT_EVAL="results_batch2/overnight/eval__${FAM}__spec-${SPEC}__msm-${MSM}__layers-${LAYERS}__seed-${SEED}.jsonl"
    echo "[$(date -u +%H:%M:%S)] [OVNT BAND] fam=${FAM} spec=${SPEC} msm=${MSM} layers=${LAYERS} seed=${SEED} msm_dir=${MSM_DIR}"
    python scripts/03_run_aft.py \
        --base_model "${BASE_MODEL}" \
        --msm_adapter_dir "${MSM_DIR}" \
        --init_adapter_dir "${STAGE_A}" \
        --data_dir data \
        --output_dir "${STAGE_B}" \
        --eta_mult 1.0 \
        --anchor kl \
        --weighting_mode convex_loss_weight \
        --lora_layers "${LAYERS}" \
        --learning_rate 1e-4 \
        --max_steps 320 \
        --save_steps 320 \
        --seed "${SEED}"
fi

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
