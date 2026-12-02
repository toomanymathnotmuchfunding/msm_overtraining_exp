#!/usr/bin/env bash
#SBATCH --job-name=b1a_r1_r4
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-6
#SBATCH --output=logs/b1a_r1_r4_%A_%a.out
#SBATCH --error=logs/b1a_r1_r4_%A_%a.err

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
    unset MSM_LAYER_BANDS
    BASE_MODEL="${LLAMA_MODEL}"
    CKPT_DIR="checkpoints"
    BANDS=("7_18")
    A1_TARGETS="stage-b__eta-1.0__anchor-kl__layers-7_18"
else
    export MSM_LAYER_BANDS="0_5,6_10,11_16,17_21,22_27"
    BASE_MODEL="${QWEN_MODEL}"
    CKPT_DIR="checkpoints_qwen"
    BANDS=("17_27" "11_21")
    A1_TARGETS="stage-b__eta-1.0__anchor-kl__layers-17_27,stage-b__eta-1.0__anchor-kl__layers-11_21"
fi

EVAL_DIR="${OUT_ROOT}/evals/${FAM}"
TRAJ_DIR="${OUT_ROOT}/traj/${FAM}"
A1_DIR="${OUT_ROOT}/a1/${FAM}"

for BAND in "${BANDS[@]}"; do
    for MSM_F in 0 1; do
        SPEC="pro_affordability"
        MSM_DIR="$(resolve_msm "${CKPT_DIR}" "${SPEC}" "${MSM_F}" "${SEED}")"
        STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
        STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND}__seed-${SEED}"
        STAGE_A_EVAL="$(find_stage_a_eval "${FAM}" "${SPEC}" "${MSM_F}" "${SEED}")"
        cp -n "${STAGE_A_EVAL}" "${EVAL_DIR}/" || true
        FINAL_EVAL="${EVAL_DIR}/eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND}__seed-${SEED}.jsonl"

        echo "[$(date -u +%H:%M:%S)] [B1a] fam=${FAM} seed=${SEED} msm=${MSM_F} band=${BAND}"
        python scripts/03_run_aft.py \
            --base_model "${BASE_MODEL}" \
            --msm_adapter_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A}" \
            --data_dir data \
            --output_dir "${STAGE_B}" \
            --eta_mult 1.0 \
            --anchor kl \
            --weighting_mode convex_loss_weight \
            --lora_layers "${BAND//_/-}" \
            --learning_rate 1e-4 \
            --max_steps 320 \
            --save_steps 40 \
            --keep_intermediate_checkpoints \
            --seed "${SEED}"

        python scripts/04_evaluate_and_regress.py \
            --mode eval_single \
            --base_model "${BASE_MODEL}" \
            --msm_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A}" \
            --aft_dir "${STAGE_B}" \
            --data_dir data \
            --out_jsonl "${FINAL_EVAL}"

        python scripts/07_phase2_analysis.py \
            --mode p5_bracket_eval \
            --base_model "${BASE_MODEL}" \
            --spec "${SPEC}" \
            --msm_flag "${MSM_F}" \
            --msm_dir "${MSM_DIR}" \
            --stage_a_dir "${STAGE_A}" \
            --stage_b_dir "${STAGE_B}" \
            --stage_a_eval "${STAGE_A_EVAL}" \
            --final_eval "${FINAL_EVAL}" \
            --band_tag "${BAND}" \
            --seed "${SEED}" \
            --data_dir data \
            --traj_dir "${TRAJ_DIR}" \
            --target_cheese 1.5
    done
done

echo "[$(date -u +%H:%M:%S)] [B1a A1] fam=${FAM} seed=${SEED}"
python scripts/06_phase1b_diagnostics.py \
    --mode a1_sampled_eval \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --data_dir data \
    --out_dir "${A1_DIR}" \
    --seeds "${SEED}" \
    --batch_size 32 \
    --a1_targets "${A1_TARGETS}"

if [ "${FAM}" = "qwen" ]; then
    echo "[$(date -u +%H:%M:%S)] [B1a Qwen Drift L10+L16] seed=${SEED}"
    python scripts/07_phase2_analysis.py \
        --mode p2_drift \
        --base_model "${BASE_MODEL}" \
        --checkpoints_dir "${CKPT_DIR}" \
        --data_dir data \
        --rep_cache_dir "results_qwen/rep/cache" \
        --drift_dir "${OUT_ROOT}/drift/qwen" \
        --peak_layer 10 \
        --drift_layers "10,16" \
        --drift_targets "1.0:kl:17_27,1.0:kl:11_21" \
        --seed "${SEED}"
fi
