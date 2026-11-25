#!/usr/bin/env bash
#SBATCH --job-name=p2v2_03_postgpu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-3
#SBATCH --output=logs/p2v2_03_postgpu_%A_%a.out
#SBATCH --error=logs/p2v2_03_postgpu_%A_%a.err

set -e
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints data results_v3 results_phase2_v2 results_phase2_v2_traj results_phase2_v2_lin results_phase2_v2_drift results_phase2_v2_summary

if ! command -v conda &> /dev/null; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
conda activate /home/ericgao/.conda/envs/msm_env
export PATH="/home/ericgao/.conda/envs/msm_env/bin:$PATH"
unset PYTHONPATH
hash -r
echo "[ENV] python=$(which python)"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE_MODEL="meta-llama/Llama-3.1-8B"


SEEDS=(42 43 44 45)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

resolve_msm() {
    local SPEC="$1"
    local MSM_F="$2"
    if [ "$MSM_F" -eq 0 ]; then
        echo "none"
    elif [ -f "checkpoints/msm__spec-${SPEC}__seed-${SEED}/adapter_config.json" ]; then
        echo "checkpoints/msm__spec-${SPEC}__seed-${SEED}"
    else
        echo "checkpoints/msm__spec-${SPEC}__seed-42"
    fi
}

# 1. P7 Multi-Seed Exact First-Order Linearization (A10) on seeds 42 and 43
if [ "$SEED" -eq 42 ] || [ "$SEED" -eq 43 ]; then
    echo ">>> [P7 / A10] Running exact linearization checks for seed=${SEED} (4 arms x 3 regimes)..."
    for PAIR in "pro_affordability:0" "pro_affordability:1" "pro_america:1" "pro_novelty:1"; do
        IFS=":" read -r SPEC MSM_F <<< "$PAIR"
        MSM_DIR=$(resolve_msm "$SPEC" "$MSM_F")
        STAGE_A="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"

        for REG_CFG in \
            "lowlr_lin:stage-b-lin:1.0" \
            "eta0.005:stage-b:0.005" \
            "eta1.0:stage-b:1.0"; do
            IFS=":" read -r REG_LBL STAG ETA <<< "$REG_CFG"
            STAGE_B="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__${STAG}__eta-${ETA}__anchor-kl__layers-all__seed-${SEED}"
            OUT_J="results_phase2_v2_lin/lin__spec-${SPEC}__msm-${MSM_F}__${REG_LBL}__seed-${SEED}.json"
            if [ -f "${STAGE_B}/adapter_config.json" ] && [ ! -f "${OUT_J}" ]; then
                echo ">>> [A10] spec=${SPEC} msm=${MSM_F} reg=${REG_LBL} seed=${SEED}"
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

# 2. A7/A9 4-Seed Before/After Kernel & Layer-12 Drift (all 4 seeds)
echo ">>> [A7/A9] Running post-Stage-B kernel & Layer-12 drift for seed=${SEED}..."
python scripts/07_phase2_analysis.py \
    --mode p2_drift \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir checkpoints \
    --data_dir data \
    --rep_cache_dir results_rep_v2/cache \
    --drift_dir results_phase2_v2_drift \
    --seed "${SEED}"

echo ">>> P2v2-03 post-GPU diagnostics finished for seed=${SEED}."
