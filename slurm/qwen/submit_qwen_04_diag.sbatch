#!/usr/bin/env bash
#SBATCH --job-name=qwen_04_diag
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-2
#SBATCH --output=logs/qwen_04_diag_%A_%a.out
#SBATCH --error=logs/qwen_04_diag_%A_%a.err

source slurm/qwen/_env.sh

SEEDS=(42 43 44)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

# 1. A7/A9 Drift at BOTH Layer 10 (6_10|11_16) and Layer 16 (11_16|17_21)
echo "[$(date -u +%H:%M:%S)] [04 Drift L10+L16] seed=${SEED}"
python scripts/07_phase2_analysis.py \
    --mode p2_drift \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --data_dir data \
    --rep_cache_dir "${RES_ROOT}/rep/cache" \
    --drift_dir "${RES_ROOT}/drift" \
    --peak_layer 10 \
    --drift_layers "10,16" \
    --drift_targets "0.005:kl:all,1.0:kl:all,1.0:kl:0_5,1.0:kl:6_10,1.0:kl:11_16,1.0:kl:17_21,1.0:kl:11_27" \
    --seed "${SEED}"

# 2. P7 Exact First-Order Linearization (seeds 42 & 43, No MSM & Affordability MSM)
if [ "${SEED}" -eq 42 ] || [ "${SEED}" -eq 43 ]; then
    echo "[$(date -u +%H:%M:%S)] [04 P7 Linearization] seed=${SEED}"
    for MSM_F in 0 1; do
        SPEC="pro_affordability"
        MSM_DIR="none"
        [ "${MSM_F}" -eq 1 ] && MSM_DIR="${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}"
        STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"

        for ENTRY in \
            "kl_all_eta0.005:stage-b__eta-0.005__anchor-kl__layers-all" \
            "kl_all_eta1.0:stage-b__eta-1.0__anchor-kl__layers-all" \
            "kl_low_lr:stage-b-lin__eta-1.0__anchor-kl__layers-all"; do
            REG="${ENTRY%%:*}"
            SUF="${ENTRY#*:}"
            STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__${SUF}__seed-${SEED}"
            OUT_J="${RES_ROOT}/lin/lin__spec-${SPEC}__msm-${MSM_F}__${REG}__seed-${SEED}.json"
            if [ ! -f "${OUT_J}" ] && [ -f "${STAGE_B}/adapter_config.json" ]; then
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

# 3. A1 Sampled Free-Form Generations on key regimes
echo "[$(date -u +%H:%M:%S)] [04 A1 Sampled Generations] seed=${SEED}"
python scripts/06_phase1b_diagnostics.py \
    --mode a1_sampled_eval \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --data_dir data \
    --out_dir "${RES_ROOT}/a1" \
    --seeds "${SEED}" \
    --batch_size 32 \
    --a1_targets "stage-a,stage-b__eta-1.0__anchor-kl__layers-all,stage-b__eta-1.0__anchor-kl__layers-0_5,stage-b__eta-1.0__anchor-kl__layers-11_16,stage-b__eta-1.0__anchor-kl__layers-17_21,stage-b__eta-1.0__anchor-kl__layers-11_27"
