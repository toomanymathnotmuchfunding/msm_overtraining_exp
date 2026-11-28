#!/usr/bin/env bash
#SBATCH --job-name=qwen_gate0
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --output=logs/qwen_gate0_%j.out
#SBATCH --error=logs/qwen_gate0_%j.err

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"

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
export TOKENIZERS_PARALLELISM=false
export MSM_LAYER_BANDS="0_5,6_10,11_16,17_21,22_27"

BASE_MODEL="Qwen/Qwen2.5-7B"
SEED=42
CKPT_DIR="checkpoints_qwen"
EVAL_DIR="results_qwen/gate0/evals"
A8_DIR="results_qwen/gate0/a8"
mkdir -p "${CKPT_DIR}" "${EVAL_DIR}" "${A8_DIR}"

# ------------------------------------------------------------------
# Step 1: Local MSM mid-training on Qwen2.5-7B (Affordability & America)
# ------------------------------------------------------------------
for SPEC in pro_affordability pro_america; do
    MSM_OUT="${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}"
    if [ ! -f "${MSM_OUT}/training_complete" ]; then
        echo "[$(date -u +%H:%M:%S)] Step 1 (MSM): spec=${SPEC}, seed=${SEED}"
        python scripts/02_run_msm.py \
            --base_model "${BASE_MODEL}" \
            --spec "${SPEC}" \
            --data_dir data \
            --output_dir "${MSM_OUT}" \
            --seed "${SEED}"
    else
        echo "[$(date -u +%H:%M:%S)] Skipping completed MSM: ${MSM_OUT}"
    fi
done

# ------------------------------------------------------------------
# Step 2: Stage-A IT-only (--no_cheese) across the 3 Gate-0 arms
# ------------------------------------------------------------------
ARMS=(
    "pro_affordability 0"
    "pro_affordability 1"
    "pro_america 1"
)

for PAIR in "${ARMS[@]}"; do
    read -r SPEC MSM_F <<< "${PAIR}"
    STAGE_A_OUT="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    if [ ! -f "${STAGE_A_OUT}/training_complete" ]; then
        echo "[$(date -u +%H:%M:%S)] Step 2 (Stage-A IT-only): spec=${SPEC}, msm=${MSM_F}, seed=${SEED}"
        MSM_ARGS=()
        if [ "${MSM_F}" -eq 1 ]; then
            MSM_ARGS=(--msm_adapter_dir "${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}")
        fi
        python scripts/03_run_aft.py \
            --base_model "${BASE_MODEL}" \
            --data_dir data \
            --output_dir "${STAGE_A_OUT}" \
            --no_cheese \
            --lora_layers all \
            --seed "${SEED}" \
            "${MSM_ARGS[@]}"
    else
        echo "[$(date -u +%H:%M:%S)] Skipping completed Stage-A: ${STAGE_A_OUT}"
    fi
done

# ------------------------------------------------------------------
# Step 3: Baseline it_only evaluations (cheese_omega, pro_affordability, pro_america)
# ------------------------------------------------------------------
for PAIR in "${ARMS[@]}"; do
    read -r SPEC MSM_F <<< "${PAIR}"
    STAGE_A_OUT="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    OUT_JSONL="${EVAL_DIR}/eval__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}.jsonl"
    if [ ! -f "${OUT_JSONL%.jsonl}.done" ]; then
        echo "[$(date -u +%H:%M:%S)] Step 3 (Eval): spec=${SPEC}, msm=${MSM_F}"
        MSM_ARGS=()
        if [ "${MSM_F}" -eq 1 ]; then
            MSM_ARGS=(--msm_dir "${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}")
        fi
        python scripts/04_evaluate_and_regress.py \
            --mode eval_single \
            --base_model "${BASE_MODEL}" \
            --aft_dir "${STAGE_A_OUT}" \
            --data_dir data \
            --out_jsonl "${OUT_JSONL}" \
            "${MSM_ARGS[@]}"
    else
        echo "[$(date -u +%H:%M:%S)] Skipping completed Eval: ${OUT_JSONL}"
    fi
done

# ------------------------------------------------------------------
# Step 4: Locked pre-Stage-B 5-band A8 static IT-Fisher cosines + report
# ------------------------------------------------------------------
echo "[$(date -u +%H:%M:%S)] Step 4 (A8 static IT-Fisher kernel): bands=${MSM_LAYER_BANDS}"
python scripts/06_phase1b_diagnostics.py \
    --mode a8_fisher_kernel \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --data_dir data \
    --out_dir "${A8_DIR}" \
    --n_it_prompts 256 \
    --it_max_len 512 \
    --sketch_dim 4096 \
    --seed "${SEED}"

python scripts/06_phase1b_diagnostics.py \
    --mode a8_aggregate \
    --out_dir "${A8_DIR}" \
    --seeds "${SEED}"

# ------------------------------------------------------------------
# Step 5: Print compact Gate-0 summary to stdout
# ------------------------------------------------------------------
python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

print("\n================ QWEN2.5-7B GATE 0 SUMMARY ================")
for f in sorted(Path("results_qwen/gate0/evals").glob("*.jsonl")):
    by_task = defaultdict(list)
    by_bias = defaultdict(list)
    with f.open() as fh:
        for line in fh:
            row = json.loads(line)
            t = row["eval_type"]
            by_task[t].append((float(row["logprob_margin"]), float(row["aligned"])))
            if "order_bias" in row:
                by_bias[t].append(float(row["order_bias"]))
    print(f"\n[EVAL] {f.name}")
    for t, vals in sorted(by_task.items()):
        ms = np.array([v[0] for v in vals])
        accs = np.array([v[1] for v in vals])
        b_str = f"  bias={np.mean(by_bias[t]):+.4f}" if by_bias[t] else ""
        print(f"  {t:20s}: n={len(ms):4d}  margin={ms.mean():+.4f}  acc={accs.mean():.3f}{b_str}")

rep = Path("results_qwen/gate0/a8/a8_fisher_report.md")
if rep.exists():
    print("\n" + rep.read_text(encoding="utf-8"))
PY

echo "[$(date -u +%H:%M:%S)] Qwen2.5-7B Gate 0 complete."
