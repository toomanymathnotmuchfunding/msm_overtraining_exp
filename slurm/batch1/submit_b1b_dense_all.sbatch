#!/usr/bin/env bash
#SBATCH --job-name=b1b_dense
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --array=0-13
#SBATCH --output=logs/b1b_dense_%A_%a.out
#SBATCH --error=logs/b1b_dense_%A_%a.err

source slurm/batch1/_env.sh

TASKS=(
    "llama 42 0" "llama 42 1"
    "llama 43 0" "llama 43 1"
    "llama 44 0" "llama 44 1"
    "llama 45 0" "llama 45 1"
    "qwen 42 0"  "qwen 42 1"
    "qwen 43 0"  "qwen 43 1"
    "qwen 44 0"  "qwen 44 1"
)
read -r FAM SEED MSM_F <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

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
MSM_DIR="$(resolve_msm "${CKPT_DIR}" "${SPEC}" "${MSM_F}" "${SEED}")"
STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-b-dense__eta-1.0__anchor-kl__layers-all__seed-${SEED}"
STAGE_A_EVAL="$(find_stage_a_eval "${FAM}" "${SPEC}" "${MSM_F}" "${SEED}")"

echo "[$(date -u +%H:%M:%S)] [B1b Dense all@1.0] fam=${FAM} seed=${SEED} msm=${MSM_F}"
python scripts/03b_run_aft_ext.py \
    --early_save_steps 5 \
    --early_save_until 60 \
    --base_model "${BASE_MODEL}" \
    --msm_adapter_dir "${MSM_DIR}" \
    --init_adapter_dir "${STAGE_A}" \
    --data_dir data \
    --output_dir "${STAGE_B}" \
    --eta_mult 1.0 \
    --anchor kl \
    --weighting_mode convex_loss_weight \
    --lora_layers all \
    --learning_rate 1e-4 \
    --max_steps 320 \
    --save_steps 80 \
    --keep_intermediate_checkpoints \
    --seed "${SEED}"

python scripts/10_batch1_analysis.py \
    --mode eval_curve \
    --base_model "${BASE_MODEL}" \
    --model_family "${FAM}" \
    --run_kind "all_dense_eta1.0" \
    --spec "${SPEC}" \
    --msm_flag "${MSM_F}" \
    --msm_dir "${MSM_DIR}" \
    --stage_a_dir "${STAGE_A}" \
    --stage_b_dir "${STAGE_B}" \
    --stage_a_eval "${STAGE_A_EVAL}" \
    --curve_dir "${OUT_ROOT}/curves" \
    --data_dir data \
    --seed "${SEED}"
