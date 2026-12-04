#!/usr/bin/env bash
#SBATCH --job-name=b2_r6_swp
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/b2_r6_swp_%A_%a.out
#SBATCH --error=logs/b2_r6_swp_%A_%a.err

source slurm/batch1/_env.sh

TASKS=(
    "llama 43 2e-3" "llama 43 1e-2" "llama 43 5e-2"
    "llama 44 2e-3" "llama 44 1e-2" "llama 44 5e-2"
    "llama 45 2e-3" "llama 45 1e-2" "llama 45 5e-2"
    "qwen 43 2e-3"  "qwen 43 1e-2"  "qwen 43 5e-2"
    "qwen 44 2e-3"  "qwen 44 1e-2"  "qwen 44 5e-2"
)
read -r FAM SEED LAM <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

if [ "${FAM}" = "llama" ]; then
    unset MSM_LAYER_BANDS
    BASE_MODEL="${LLAMA_MODEL}"
    CKPT_DIR="checkpoints"
else
    export MSM_LAYER_BANDS="0_5,6_10,11_16,17_21,22_27"
    BASE_MODEL="${QWEN_MODEL}"
    CKPT_DIR="checkpoints_qwen"
fi

SPEC="pro_affordability"
STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-0__stage-a__seed-${SEED}"
STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-0__stage-b-l2-${LAM}__eta-1.0__anchor-kl__layers-all__seed-${SEED}"
OUT_EVAL="results_batch2/r6_sweep/eval__${FAM}__msm-0__l2-${LAM}__seed-${SEED}.jsonl"

echo "[$(date -u +%H:%M:%S)] [R6 Sweep] fam=${FAM} seed=${SEED} lambda=${LAM}"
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

if [ ! -f "${OUT_EVAL}" ]; then
    python scripts/04_evaluate_and_regress.py \
        --mode eval_single \
        --base_model "${BASE_MODEL}" \
        --msm_dir "none" \
        --init_adapter_dir "${STAGE_A}" \
        --aft_dir "${STAGE_B}" \
        --data_dir data \
        --out_jsonl "${OUT_EVAL}"
fi
