#!/usr/bin/env bash
#SBATCH --job-name=p2v2_04_report
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/p2v2_04_report_%j.out
#SBATCH --error=logs/p2v2_04_report_%j.err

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


echo ">>> [1/3] Linking Stage-A baselines (4 primary arms x 4 seeds) into results_phase2_v2/..."
for SPEC_MSM in "pro_affordability__msm-0" "pro_affordability__msm-1" "pro_america__msm-1" "pro_novelty__msm-1"; do
    for SEED in 42 43 44 45; do
        SRC="results_v3/eval__spec-${SPEC_MSM}__stage-a__seed-${SEED}.jsonl"
        [ -f "$SRC" ] && cp -f "$SRC" results_phase2_v2/
    done
done

echo ">>> [2/3] Running Step 4 Regressions & Plots on results_phase2_v2/..."
python scripts/04_evaluate_and_regress.py --mode regress --results_dir results_phase2_v2
python scripts/04_evaluate_and_regress.py --mode plot --results_dir results_phase2_v2

echo ">>> [3/3] Compiling P4/P5 Falsification, P7 Linearization, P8 Anchor, A7/A9 Drift, & A2/A3 Cor.1..."
python scripts/07_phase2_analysis.py \
    --mode p2_master_report \
    --results_p2_dir results_phase2_v2 \
    --traj_dir results_phase2_v2_traj \
    --lin_dir results_phase2_v2_lin \
    --drift_dir results_phase2_v2_drift \
    --a8_json results_diag_v2/a8_predicted_band_ranking.json \
    --rep_cache_dir results_rep_v2/cache \
    --out_dir results_phase2_v2_summary \
    --seeds 42,43,44,45

echo ">>> PHASE 2 v2 COMPLETE! Download these single-shot bundles:"
echo "    - phase2_v2_all_reports.md"
echo "    - phase2_v2_reports.zip"
