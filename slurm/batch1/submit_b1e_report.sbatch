#!/usr/bin/env bash
#SBATCH --job-name=b1e_rep
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/b1e_rep_%j.out
#SBATCH --error=logs/b1e_rep_%j.err

source slurm/batch1/_env.sh

python scripts/04_evaluate_and_regress.py --mode regress --results_dir "${OUT_ROOT}/evals/llama"
python scripts/04_evaluate_and_regress.py --mode regress --results_dir "${OUT_ROOT}/evals/qwen"
python scripts/06_phase1b_diagnostics.py --mode a1_aggregate --out_dir "${OUT_ROOT}/a1/llama"
python scripts/06_phase1b_diagnostics.py --mode a1_aggregate --out_dir "${OUT_ROOT}/a1/qwen"
python scripts/09_eval_nonanchor_capability.py --mode aggregate --out_dir "${OUT_ROOT}/capability"
python scripts/10_batch1_analysis.py --mode export_unparsed_a1 --out_dir "${OUT_ROOT}/unparsed_a1_audit"

python - <<'PY'
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("s7", "scripts/07_phase2_analysis.py")
s7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s7)
s7.build_p2_drift_report(Path("results_batch1/drift/qwen"), Path("results_batch1/drift/qwen"))
PY

python scripts/10_batch1_analysis.py --mode compile_batch1 --out_dir "${OUT_ROOT}"
echo "[$(date -u +%H:%M:%S)] BATCH 1 COMPLETE: ${OUT_ROOT}/batch1_all_reports.md"
