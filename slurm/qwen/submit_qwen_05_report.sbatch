#!/usr/bin/env bash
#SBATCH --job-name=qwen_05_rep
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/qwen_05_rep_%j.out
#SBATCH --error=logs/qwen_05_rep_%j.err

source slurm/qwen/_env.sh

echo "[$(date -u +%H:%M:%S)] [05 Regress & Plot]"
python scripts/04_evaluate_and_regress.py --mode regress --results_dir "${RES_ROOT}/evals"
python scripts/04_evaluate_and_regress.py --mode plot    --results_dir "${RES_ROOT}/evals"

echo "[$(date -u +%H:%M:%S)] [05 A1 Aggregate]"
python scripts/06_phase1b_diagnostics.py --mode a1_aggregate --out_dir "${RES_ROOT}/a1"

echo "[$(date -u +%H:%M:%S)] [05 Master Bundle]"
python scripts/07_phase2_analysis.py \
    --mode p2_master_report \
    --results_p2_dir "${RES_ROOT}/evals" \
    --traj_dir "${RES_ROOT}/traj" \
    --lin_dir "${RES_ROOT}/lin" \
    --drift_dir "${RES_ROOT}/drift" \
    --a8_json "${RES_ROOT}/a8/a8_predicted_band_ranking.json" \
    --rep_cache_dir "${RES_ROOT}/rep/cache" \
    --out_dir "${RES_ROOT}/summary" \
    --seeds "42,43,44" \
    --bundle_prefix "${RES_ROOT}/summary/qwen" \
    --a8_report "${RES_ROOT}/a8/a8_fisher_report.md" \
    --a1_report "${RES_ROOT}/a1/a1_sampled_vs_logprob.md"

echo "[$(date -u +%H:%M:%S)] COMPLETE: ${RES_ROOT}/summary/qwen_all_reports.md & qwen_reports.zip"
