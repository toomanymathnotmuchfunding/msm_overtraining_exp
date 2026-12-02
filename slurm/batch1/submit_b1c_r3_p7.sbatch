#!/usr/bin/env bash
#SBATCH --job-name=b1c_r3_p7
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-6
#SBATCH --output=logs/b1c_r3_p7_%A_%a.out
#SBATCH --error=logs/b1c_r3_p7_%A_%a.err

source slurm/batch1/_env.sh

TASKS=(
    "llama 42 r3"
    "llama 43 r3"
    "llama 44 p7"
    "llama 45 p7"
    "qwen 42 r3"
    "qwen 43 r3"
    "qwen 44 p7"
)
read -r FAM SEED MODE <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"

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

if [ "${MODE}" = "r3" ]; then
    for MSM_F in 0 1; do
        MSM_DIR="$(resolve_msm "${CKPT_DIR}" "${SPEC}" "${MSM_F}" "${SEED}")"
        STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
        STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-b-constlr__eta-1.0__anchor-kl__layers-all__seed-${SEED}"
        STAGE_A_EVAL="$(find_stage_a_eval "${FAM}" "${SPEC}" "${MSM_F}" "${SEED}")"

        echo "[$(date -u +%H:%M:%S)] [B1c R3 const-LR] fam=${FAM} seed=${SEED} msm=${MSM_F}"
        python scripts/03b_run_aft_ext.py \
            --lr_scheduler_type constant \
            --early_save_steps 25 \
            --early_save_until 100 \
            --base_model "${BASE_MODEL}" \
            --msm_adapter_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A}" \
            --data_dir data \
            --output_dir "${STAGE_B}" \
            --eta_mult 1.0 \
            --anchor kl \
            --weighting_mode convex_loss_weight \
            --lora_layers all \
            --learning_rate 2e-5 \
            --max_steps 800 \
            --save_steps 100 \
            --keep_intermediate_checkpoints \
            --seed "${SEED}"

        python scripts/10_batch1_analysis.py \
            --mode eval_curve \
            --base_model "${BASE_MODEL}" \
            --model_family "${FAM}" \
            --run_kind "r3_constlr_2e5" \
            --spec "${SPEC}" \
            --msm_flag "${MSM_F}" \
            --msm_dir "${MSM_DIR}" \
            --stage_a_dir "${STAGE_A}" \
            --stage_b_dir "${STAGE_B}" \
            --stage_a_eval "${STAGE_A_EVAL}" \
            --curve_dir "${OUT_ROOT}/curves" \
            --data_dir data \
            --seed "${SEED}"
    done
else
    # Remaining-seed P7: train missing 60-step low-LR run, then run exact linearization on all 3 regimes
    for MSM_F in 0 1; do
        MSM_DIR="$(resolve_msm "${CKPT_DIR}" "${SPEC}" "${MSM_F}" "${SEED}")"
        STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
        STAGE_B_LIN="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-b-lin__eta-1.0__anchor-kl__layers-all__seed-${SEED}"

        echo "[$(date -u +%H:%M:%S)] [B1c Low-LR 60-step] fam=${FAM} seed=${SEED} msm=${MSM_F}"
        python scripts/03_run_aft.py \
            --base_model "${BASE_MODEL}" \
            --msm_adapter_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A}" \
            --data_dir data \
            --output_dir "${STAGE_B_LIN}" \
            --eta_mult 1.0 \
            --anchor kl \
            --weighting_mode convex_loss_weight \
            --lora_layers all \
            --learning_rate 2e-5 \
            --max_steps 60 \
            --save_steps 60 \
            --seed "${SEED}"

        for ENTRY in \
            "kl_all_eta0.005:stage-b__eta-0.005__anchor-kl__layers-all" \
            "kl_all_eta1.0:stage-b__eta-1.0__anchor-kl__layers-all" \
            "kl_low_lr:stage-b-lin__eta-1.0__anchor-kl__layers-all"; do
            REG="${ENTRY%%:*}"
            SUF="${ENTRY#*:}"
            STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__${SUF}__seed-${SEED}"
            OUT_J="${OUT_ROOT}/lin/${FAM}/lin__spec-${SPEC}__msm-${MSM_F}__${REG}__seed-${SEED}.json"
            if [ ! -f "${OUT_J}" ] && [ -f "${STAGE_B}/adapter_config.json" ]; then
                echo "[$(date -u +%H:%M:%S)] [B1c P7] fam=${FAM} seed=${SEED} msm=${MSM_F} reg=${REG}"
                python scripts/05_analyze_representations.py \
                    --mode linearization \
                    --base_model "${BASE_MODEL}" \
                    --msm_dir "${MSM_DIR}" \
                    --init_adapter_dir "${STAGE_A}" \
                    --stage_b_dir "${STAGE_B}" \
                    --data_dir data \
                    --out_json "${OUT_J}" \
                    --seed "${SEED}"
            fi
        done
    done
fi
