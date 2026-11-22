#!/usr/bin/env bash
#SBATCH --job-name=p2_02_post
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/p2_02_post_%j.out
#SBATCH --error=logs/p2_02_post_%j.err

set -e
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints data results_v3 results_pilot results_rep_v2

if ! command -v conda &> /dev/null; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
conda activate msm_env

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE_MODEL="meta-llama/Llama-3.1-8B"


ANCHOR="${ANCHOR:-kl}"

echo ">>> [1/3] Compiling Full 4-Seed Regressions & Plots (results_v3/)..."
python scripts/04_evaluate_and_regress.py --mode regress --results_dir results_v3
python scripts/04_evaluate_and_regress.py --mode plot --results_dir results_v3

echo ">>> [2/3] Evaluating Multi-Eta Corollary 1 (A2, A4) across seeds 42-45..."
for SEED in 42 43 44 45; do
    python scripts/05_analyze_representations.py \
        --mode cor1_eval \
        --base_model "${BASE_MODEL}" \
        --checkpoints_dir checkpoints \
        --data_dir data \
        --results_dir results_v3 \
        --out_dir results_rep_v2 \
        --sketch_dim 4096 \
        --peak_layer 12 \
        --anchor "${ANCHOR}" \
        --seed "${SEED}"
done
python scripts/05_analyze_representations.py \
    --mode aggregate_seeds \
    --out_dir results_rep_v2 \
    --seeds 42,43,44,45 \
    --peak_layer 12

echo ">>> [3/3] Running Exact First-Order Linearization Check (A10 / R9, seed=42)..."
for ARM_CFG in \
    "pro_affordability:0:none" \
    "pro_affordability:1:checkpoints/msm__spec-pro_affordability__seed-42" \
    "pro_america:1:checkpoints/msm__spec-pro_america__seed-42" \
    "pro_environment:1:checkpoints/msm__spec-pro_environment__seed-42"; do
    IFS=":" read -r SPEC MSM_F MSM_DIR <<< "$ARM_CFG"
    STAGE_A="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-42"
    for STAG in "stage-b-lin" "stage-b"; do
        STAGE_B="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__${STAG}__eta-1.0__anchor-${ANCHOR}__layers-all__seed-42"
        if [ -f "${STAGE_B}/adapter_config.json" ]; then
            python scripts/05_analyze_representations.py \
                --mode linearization \
                --base_model "${BASE_MODEL}" \
                --msm_dir "${MSM_DIR}" \
                --init_adapter_dir "${STAGE_A}" \
                --stage_b_dir "${STAGE_B}" \
                --data_dir data \
                --out_json "results_rep_v2/linearization__spec-${SPEC}__msm-${MSM_F}__${STAG}__anchor-${ANCHOR}__seed-42.json" \
                --seed 42
        fi
    done
done

echo ">>> Phase 2 post-processing complete!"
