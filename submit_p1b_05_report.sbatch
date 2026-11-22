#!/usr/bin/env bash
#SBATCH --job-name=p1b_05_report
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/p1b_05_report_%j.out
#SBATCH --error=logs/p1b_05_report_%j.err

set -e
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints data results_v3 results_diag_v2 results_pilot_low_eta results_pilot_p5 results_rep_v2

if ! command -v conda &> /dev/null; then
    module load miniforge 2>/dev/null || module load anaconda3 2>/dev/null || true
fi
eval "$(conda shell.bash hook)"
conda activate msm_env

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE_MODEL="meta-llama/Llama-3.1-8B"


echo ">>> [1/6] Combining full 9-point KL eta sweep (0.0005..4.0) into results_pilot_low_eta/..."
for f in results_v3/eval__spec-pro_affordability__msm-*__stage-a__seed-42.jsonl \
         results_pilot/eval__spec-pro_affordability__msm-*__stage-b__eta-*__anchor-kl__layers-all__seed-42.jsonl; do
    [ -f "$f" ] && cp -f "$f" results_pilot_low_eta/
done
python scripts/04_evaluate_and_regress.py --mode regress --results_dir results_pilot_low_eta
python scripts/04_evaluate_and_regress.py --mode plot --results_dir results_pilot_low_eta

echo ">>> [2/6] Compiling A1 Sampled Generation Report..."
python scripts/06_phase1b_diagnostics.py --mode a1_aggregate --out_dir results_diag_v2

echo ">>> [3/6] Running A2 & A3 Full Corollary 1 + Item-Level Bootstrap Correlations..."
python scripts/06_phase1b_diagnostics.py \
    --mode a2_a3_cor1 \
    --rep_cache_dir results_rep_v2/cache \
    --out_dir results_diag_v2 \
    --seeds 42,43,44,45 \
    --etas 0.0005,0.001,0.002,0.005,0.01,0.05,0.25,1.0,4.0

echo ">>> [4/6] Aggregating A8 IT-Anchor Fisher Kernel & Pre-Registered P4 Band Rankings..."
python scripts/06_phase1b_diagnostics.py --mode a8_aggregate --out_dir results_diag_v2 --seeds 42,43,44,45

echo ">>> [5/6] Aggregating A7/A9 Drift & Updated 5-Arm Rep Report..."
python scripts/06_phase1b_diagnostics.py --mode a7_a9_aggregate --out_dir results_diag_v2 --seeds 42,43,44,45
python scripts/05_analyze_representations.py --mode aggregate_seeds --out_dir results_rep_v2 --seeds 42,43,44,45 --peak_layer 12

echo ">>> [6/6] Compiling P5 Band 25-31 Matched-Fit Trajectory Report..."
python scripts/06_phase1b_diagnostics.py --mode p5_report --p5_eval_dir results_pilot_p5 --checkpoints_dir checkpoints --out_dir results_diag_v2 --seed 42

echo ">>> Phase 1b ALL REPORTS COMPLETE! Inspect:"
echo "    - results_diag_v2/a8_fisher_report.md               (A8 IT-Fisher kernel & P4 rankings)"
echo "    - results_diag_v2/a7_a9_drift_report.md             (A7/A9 activation & kernel drift)"
echo "    - results_diag_v2/a2_a3_corollary1_report.md        (A2/A3 full Corollary 1)"
echo "    - results_diag_v2/a1_sampled_vs_logprob.md          (A1 sampled generation check)"
echo "    - results_diag_v2/p5_band25_31_trajectory.md        (P5 band 25-31 matched-fit curve)"
echo "    - results_pilot_low_eta/regression_cheese_omega_v2.md      (P2 low-eta saturation)"
echo "    - results_pilot_low_eta/regression_pro_affordability_v2.md (P2 low-eta OOD curve)"
