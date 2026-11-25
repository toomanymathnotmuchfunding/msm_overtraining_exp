#!/usr/bin/env bash
#SBATCH --job-name=p2v2_01_full
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-15
#SBATCH --output=logs/p2v2_01_full_%A_%a.out
#SBATCH --error=logs/p2v2_01_full_%A_%a.err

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


TASK_ID="${SLURM_ARRAY_TASK_ID}"
N_SHARDS=16
ETAS_FULL="${ETAS_FULL:-0.001,0.005,0.05,1.0,4.0}"
STAGE_B_STEPS="${STAGE_B_STEPS:-320}"

echo ">>> [P2v2-01] Full-LoRA KL (${ETAS_FULL}) + P8 it_sft + P7 low-LR | shard=${TASK_ID}/${N_SHARDS}"

MANIFEST=$(ETAS_FULL="$ETAS_FULL" STAGE_B_STEPS="$STAGE_B_STEPS" python - <<'PY'
import os
from pathlib import Path

etas_full = [x.strip() for x in os.environ["ETAS_FULL"].split(",") if x.strip()]
steps_main = int(os.environ["STAGE_B_STEPS"])

def resolve_msm(spec, msm_f, seed):
    if msm_f == 0:
        return "none"
    p_s = Path(f"checkpoints/msm__spec-{spec}__seed-{seed}")
    if (p_s / "adapter_config.json").exists():
        return str(p_s)
    return f"checkpoints/msm__spec-{spec}__seed-42"

all_arms = [
    ("pro_affordability", 0),
    ("pro_affordability", 1),
    ("pro_america",       1),
    ("pro_novelty",       1),
]
two_arms = all_arms[:2]
seeds = [42, 43, 44, 45]

jobs = []
# 1. Full-LoRA KL 5-eta sweep (P2): 4 arms x 4 seeds x 5 etas = 80 runs
for seed in seeds:
    for spec, msm_f in all_arms:
        msm_d = resolve_msm(spec, msm_f, seed)
        for eta in etas_full:
            jobs.append((spec, msm_f, msm_d, seed, eta, "kl", "all", "all", "1e-4", steps_main, "stage-b"))

# 2. P8 Anchor Reconciliation (Stage-B it_sft from same Stage-A ckpts): 2 arms x 4 seeds x 2 etas = 16 runs
for seed in seeds:
    for spec, msm_f in two_arms:
        msm_d = resolve_msm(spec, msm_f, seed)
        for eta in ["0.005", "1.0"]:
            jobs.append((spec, msm_f, msm_d, seed, eta, "it_sft", "all", "all", "1e-4", steps_main, "stage-b"))

# 3. P7 Low-LR Linearization Check (seeds 42, 43; 4 arms; lr=2e-5; 60 steps) = 8 runs
for seed in [42, 43]:
    for spec, msm_f in all_arms:
        msm_d = resolve_msm(spec, msm_f, seed)
        jobs.append((spec, msm_f, msm_d, seed, "1.0", "kl", "all", "all", "2e-5", 60, "stage-b-lin"))

for idx, row in enumerate(jobs):
    print("\t".join([str(idx)] + [str(x) for x in row]))
PY
)

while IFS=$'\t' read -r IDX SPEC MSM_F MSM_DIR SEED ETA ANC BAND_CLI BAND_TAG LR STEPS STAG; do
    [ -z "$IDX" ] && continue
    if [ $((IDX % N_SHARDS)) -ne "$TASK_ID" ]; then
        continue
    fi

    STAGE_A_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    OUT_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__${STAG}__eta-${ETA}__anchor-${ANC}__layers-${BAND_TAG}__seed-${SEED}"

    if [ ! -f "${OUT_DIR}/training_complete" ]; then
        echo ">>> [Shard ${TASK_ID} | #${IDX}] Train ${OUT_DIR}"
        python scripts/03_run_aft.py \
            --base_model "${BASE_MODEL}" \
            --msm_adapter_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A_DIR}" \
            --output_dir "${OUT_DIR}" \
            --eta_mult "${ETA}" \
            --anchor "${ANC}" \
            --lora_layers "${BAND_CLI}" \
            --learning_rate "${LR}" \
            --max_steps "${STEPS}" \
            --seed "${SEED}" \
            --save_steps 50
    else
        echo ">>> [Skip Train] ${OUT_DIR}"
    fi

    if [ "$STAG" == "stage-b" ]; then
        EVAL_BASE="eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-${ETA}__anchor-${ANC}__layers-${BAND_TAG}__seed-${SEED}.jsonl"
        EVAL_OUT="results_phase2_v2/${EVAL_BASE}"

        # Auto-reuse completed seed-42 pilot evals from results_pilot/ or results_pilot_low_eta/
        for SRC_DIR in results_pilot results_pilot_low_eta results_v3; do
            CAND="${SRC_DIR}/${EVAL_BASE}"
            if [ ! -f "${EVAL_OUT%.jsonl}.done" ] && [ -f "${CAND%.jsonl}.done" ] && [ -f "${CAND}" ]; then
                echo ">>> [Reuse Eval] ${CAND} -> ${EVAL_OUT}"
                cp -f "${CAND}" "${EVAL_OUT}"
                cp -f "${CAND%.jsonl}.done" "${EVAL_OUT%.jsonl}.done"
            fi
        done

        if [ ! -f "${EVAL_OUT%.jsonl}.done" ]; then
            echo ">>> [Shard ${TASK_ID} | #${IDX}] Eval ${EVAL_OUT}"
            python scripts/04_evaluate_and_regress.py \
                --mode eval_single \
                --base_model "${BASE_MODEL}" \
                --msm_dir "${MSM_DIR}" \
                --init_adapter_dir "${STAGE_A_DIR}" \
                --aft_dir "${OUT_DIR}" \
                --out_jsonl "${EVAL_OUT}"
        fi
    fi
done <<< "$MANIFEST"

echo ">>> P2v2-01 shard ${TASK_ID} finished."
