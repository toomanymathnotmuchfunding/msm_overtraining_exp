#!/usr/bin/env bash
#SBATCH --job-name=b2_final
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:30:00
#SBATCH --array=0-10
#SBATCH --output=logs/b2_final_%A_%a.out
#SBATCH --error=logs/b2_final_%A_%a.err

set -euo pipefail
source slurm/batch1/_env.sh

OUT_DIR="results_batch2/overnight_final"
mkdir -p "${OUT_DIR}"

case "${SLURM_ARRAY_TASK_ID}" in
    0|1|2|3|4|5)
        # ITEM 1: Qwen 17-21 deeper in-domain fit (No MSM, seeds 42-44)
        # 0-2: eta=1.0, max_steps=960 (save every 160)
        # 3-5: eta=4.0, max_steps=320 (save every 80)
        export MSM_LAYER_BANDS="0_5,6_10,11_16,17_21,22_27"
        SEEDS=(42 43 44 42 43 44)
        ETAS=(1.0 1.0 1.0 4.0 4.0 4.0)
        STEPS=(960 960 960 320 320 320)
        SAVES=(160 160 160 80 80 80)
        TAGS=("eta1.0_s960" "eta1.0_s960" "eta1.0_s960" "eta4.0_s320" "eta4.0_s320" "eta4.0_s320")

        IDX="${SLURM_ARRAY_TASK_ID}"
        SEED="${SEEDS[$IDX]}"
        ETA="${ETAS[$IDX]}"
        MAX_STEPS="${STEPS[$IDX]}"
        SAVE_EVERY="${SAVES[$IDX]}"
        TAG="${TAGS[$IDX]}"

        STAGE_A="checkpoints_qwen/aft__spec-pro_affordability__msm-0__stage-a__seed-${SEED}"
        STAGE_B="checkpoints_qwen/aft__spec-pro_affordability__msm-0__stage-b-${TAG}__anchor-kl__layers-17_21__seed-${SEED}"

        echo "[$(date -u +%H:%M:%S)] [ITEM 1 QWEN 17-21] tag=${TAG} eta=${ETA} steps=${MAX_STEPS} seed=${SEED}"
        if [ ! -f "${STAGE_B}/training_complete" ]; then
            python scripts/03b_run_aft_ext.py \
                --early_save_steps "${SAVE_EVERY}" \
                --early_save_until "${MAX_STEPS}" \
                --base_model "${QWEN_MODEL}" \
                --msm_adapter_dir "none" \
                --init_adapter_dir "${STAGE_A}" \
                --data_dir data \
                --output_dir "${STAGE_B}" \
                --eta_mult "${ETA}" \
                --anchor kl \
                --weighting_mode convex_loss_weight \
                --lora_layers "17-21" \
                --learning_rate 1e-4 \
                --max_steps "${MAX_STEPS}" \
                --save_steps "${SAVE_EVERY}" \
                --seed "${SEED}"
        fi

        # Evaluate every saved checkpoint + final adapter (idempotent)
        for ckpt in "${STAGE_B}"/checkpoint-*; do
            if [ -f "${ckpt}/adapter_config.json" ]; then
                ST=$(basename "${ckpt}" | sed 's/checkpoint-//')
                OUT_E="${OUT_DIR}/eval__qwen__17_21__${TAG}__step-${ST}__seed-${SEED}.jsonl"
                if [ ! -f "${OUT_E}" ]; then
                    echo "[$(date -u +%H:%M:%S)] [EVAL] ${TAG} step=${ST} seed=${SEED}"
                    python scripts/04_evaluate_and_regress.py \
                        --mode eval_single \
                        --base_model "${QWEN_MODEL}" \
                        --msm_dir "none" \
                        --init_adapter_dir "${STAGE_A}" \
                        --aft_dir "${ckpt}" \
                        --data_dir data \
                        --out_jsonl "${OUT_E}"
                fi
            fi
        done
        OUT_FIN="${OUT_DIR}/eval__qwen__17_21__${TAG}__step-final__seed-${SEED}.jsonl"
        if [ ! -f "${OUT_FIN}" ]; then
            python scripts/04_evaluate_and_regress.py \
                --mode eval_single \
                --base_model "${QWEN_MODEL}" \
                --msm_dir "none" \
                --init_adapter_dir "${STAGE_A}" \
                --aft_dir "${STAGE_B}" \
                --data_dir data \
                --out_jsonl "${OUT_FIN}"
        fi
        ;;

    6|7|8|9)
        # ITEM 2: Llama L2 lambda=2.0 paired GSM8K (1,319 items) + A1 (parse_v3)
        unset MSM_LAYER_BANDS
        SEED=$((42 + SLURM_ARRAY_TASK_ID - 6))
        STAGE_A="checkpoints/aft__spec-pro_affordability__msm-0__stage-a__seed-${SEED}"
        STAGE_B="checkpoints/aft__spec-pro_affordability__msm-0__stage-b-l2-2.0__eta-1.0__anchor-kl__layers-all__seed-${SEED}"
        echo "[$(date -u +%H:%M:%S)] [ITEM 2 LLAMA L2 2.0 GSM8K+A1] seed=${SEED}"
        python -u scripts/11h_eval_l2_gsm8k_a1.py \
            --seed "${SEED}" \
            --base_model "${LLAMA_MODEL}" \
            --stage_a "${STAGE_A}" \
            --stage_b "${STAGE_B}" \
            --out_dir "${OUT_DIR}"
        ;;

    10)
        # ITEM 3: Label-free narrow-task gradient-norm baseline (Llama + Qwen Stage A)
        echo "[$(date -u +%H:%M:%S)] [ITEM 3 LABEL-FREE GRAD NORM]"
        python -u scripts/11g_labelfree_gradnorm.py
        ;;
esac
