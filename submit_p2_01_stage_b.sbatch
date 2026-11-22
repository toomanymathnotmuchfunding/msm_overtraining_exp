#!/usr/bin/env bash
#SBATCH --job-name=p2_01_stage_b
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/p2_01_stage_b_%A_%a.out
#SBATCH --error=logs/p2_01_stage_b_%A_%a.err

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


TASK_ID="${SLURM_ARRAY_TASK_ID}"
N_SHARDS=16
ANCHOR="${ANCHOR:-kl}"
ETAS_FULL="${ETAS_FULL:-0.05,0.25,1.0,4.0}"
ETAS_EARLY="${ETAS_EARLY:-0.05,0.25,1.0}"
MAX_STEPS="${STAGE_B_STEPS:-320}"

echo ">>> Phase 2 Stage B config: ANCHOR=${ANCHOR} ETAS_FULL=${ETAS_FULL} ETAS_EARLY=${ETAS_EARLY} STEPS=${MAX_STEPS}"

MANIFEST=$(ANCHOR="$ANCHOR" ETAS_FULL="$ETAS_FULL" ETAS_EARLY="$ETAS_EARLY" MAX_STEPS="$MAX_STEPS" python - <<'PY'
import os

anchor = os.environ["ANCHOR"]
etas_full = [x.strip() for x in os.environ["ETAS_FULL"].split(",") if x.strip()]
etas_early = [x.strip() for x in os.environ["ETAS_EARLY"].split(",") if x.strip()]
max_steps = int(os.environ["MAX_STEPS"])

all_arms = [
    ("pro_affordability", 0, "none"),
    ("pro_affordability", 1, "seed"),
    ("pro_america",       1, "seed"),
    ("pro_environment",   1, "42"),
]
two_arms = all_arms[:2]
seeds = [42, 43, 44, 45]

def msm_path(spec, msm_f, msm_mode, seed):
    if msm_f == 0:
        return "none"
    s = seed if msm_mode == "seed" else 42
    return f"checkpoints/msm__spec-{spec}__seed-{s}"

jobs = []
# 1. Full-LoRA eta-grid (R8): 4 arms x 4 seeds x 4 etas = 64 runs
for seed in seeds:
    for spec, msm_f, msm_mode in all_arms:
        for eta in etas_full:
            jobs.append((spec, msm_f, msm_path(spec, msm_f, msm_mode, seed), seed, eta, anchor, "all", "all", "1e-4", max_steps, "stage-b"))

# 2. Early 0-6 3-eta grid (R2): 4 arms x 4 seeds x 3 etas = 48 runs
for seed in seeds:
    for spec, msm_f, msm_mode in all_arms:
        for eta in etas_early:
            jobs.append((spec, msm_f, msm_path(spec, msm_f, msm_mode, seed), seed, eta, anchor, "0-6", "0_6", "1e-4", max_steps, "stage-b"))

# 3. Remaining 4 layer bands at eta=1.0 (R6): 2 arms x 4 seeds x 4 bands = 32 runs
for seed in seeds:
    for spec, msm_f, msm_mode in two_arms:
        for band_cli, band_tag in [("7-12", "7_12"), ("13-18", "13_18"), ("19-24", "19_24"), ("25-31", "25_31")]:
            jobs.append((spec, msm_f, msm_path(spec, msm_f, msm_mode, seed), seed, "1.0", anchor, band_cli, band_tag, "1e-4", max_steps, "stage-b"))

# 4. R9 Low-LR Linearization check (seed=42, 4 arms, lr=2e-5, 60 steps) = 4 runs
for spec, msm_f, msm_mode in all_arms:
    jobs.append((spec, msm_f, msm_path(spec, msm_f, msm_mode, 42), 42, "1.0", anchor, "all", "all", "2e-5", 60, "stage-b-lin"))

for idx, row in enumerate(jobs):
    print("	".join([str(idx)] + [str(x) for x in row]))
PY
)

while IFS=$'	' read -r IDX SPEC MSM_F MSM_DIR SEED ETA ANC BAND_CLI BAND_TAG LR STEPS STAG; do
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

    # Skip main panel eval for the dedicated R9 linearization checkpoints
    if [ "$STAG" == "stage-b" ]; then
        EVAL_OUT="results_v3/eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-${ETA}__anchor-${ANC}__layers-${BAND_TAG}__seed-${SEED}.jsonl"
        PILOT_COPY="results_pilot/eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-${ETA}__anchor-${ANC}__layers-${BAND_TAG}__seed-${SEED}.jsonl"
        if [ ! -f "${EVAL_OUT%.jsonl}.done" ] && [ -f "${PILOT_COPY%.jsonl}.done" ]; then
            echo ">>> [Reuse Pilot Eval] ${PILOT_COPY} -> ${EVAL_OUT}"
            cp -f "${PILOT_COPY}" "${EVAL_OUT}"
            cp -f "${PILOT_COPY%.jsonl}.done" "${EVAL_OUT%.jsonl}.done"
        fi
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

echo ">>> Phase 2 Stage-B shard ${TASK_ID} finished."
