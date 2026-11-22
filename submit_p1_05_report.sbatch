#!/usr/bin/env bash
#SBATCH --job-name=p1_05_report
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/p1_05_report_%j.out
#SBATCH --error=logs/p1_05_report_%j.err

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


echo ">>> [1/3] Linking Stage-A seed=42 baselines into results_pilot/..."
for f in results_v3/eval__*__stage-a__seed-42.jsonl; do
    [ -f "$f" ] && cp -f "$f" results_pilot/
done

echo ">>> [2/3] Compiling Phase 1 Pilot Reports & Plots (results_pilot/)..."
python scripts/04_evaluate_and_regress.py --mode regress --results_dir results_pilot
python scripts/04_evaluate_and_regress.py --mode plot --results_dir results_pilot

echo ">>> [3/3] Writing Timestamped Pre-Registered A9 Band Predictions (results_rep_v2/)..."
python scripts/05_analyze_representations.py \
    --mode aggregate_seeds \
    --out_dir results_rep_v2 \
    --seeds 42,43,44,45 \
    --peak_layer 12

echo ">>> Phase 1 complete! Inspect:"
echo "    - results_pilot/regression_cheese_omega_v2.md"
echo "    - results_pilot/regression_pro_affordability_v2.md"
echo "    - results_rep_v2/predicted_band_ranking.md"
