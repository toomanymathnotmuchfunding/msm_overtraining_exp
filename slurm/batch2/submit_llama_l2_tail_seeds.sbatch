#!/usr/bin/env bash
#SBATCH --job-name=b2_l2t4
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/b2_l2t4_%A_%a.out
#SBATCH --error=logs/b2_l2t4_%A_%a.err

source slurm/batch1/_env.sh
unset MSM_LAYER_BANDS

TASKS=(
    "43 1.0" "44 1.0" "45 1.0"
    "43 2.0" "44 2.0" "45 2.0"
    "43 5.0" "44 5.0" "45 5.0"
)
read -r SEED LAM <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

SPEC="pro_affordability"
STAGE_A="checkpoints/aft__spec-${SPEC}__msm-0__stage-a__seed-${SEED}"
STAGE_B="checkpoints/aft__spec-${SPEC}__msm-0__stage-b-l2-${LAM}__eta-1.0__anchor-kl__layers-all__seed-${SEED}"
OUT_EVAL="results_batch2/r6_sweep/eval__llama__msm-0__l2-${LAM}__seed-${SEED}.jsonl"

echo "[$(date -u +%H:%M:%S)] [LLAMA L2 TAIL ALL-SEEDS] seed=${SEED} lambda=${LAM}"
python scripts/03b_run_aft_ext.py \
    --stage_a_l2_weight "${LAM}" \
    --base_model "${LLAMA_MODEL}" \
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
        --base_model "${LLAMA_MODEL}" \
        --msm_dir "none" \
        --init_adapter_dir "${STAGE_A}" \
        --aft_dir "${STAGE_B}" \
        --data_dir data \
        --out_jsonl "${OUT_EVAL}"
fi
