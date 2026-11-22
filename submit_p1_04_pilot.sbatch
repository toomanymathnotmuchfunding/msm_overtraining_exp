#!/usr/bin/env bash
#SBATCH --job-name=p1_04_pilot
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/p1_04_pilot_%A_%a.out
#SBATCH --error=logs/p1_04_pilot_%A_%a.err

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
N_SHARDS=4
SEED=42
MAX_STEPS="${STAGE_B_STEPS:-320}"

# 16 pilot runs on seed=42:
#   - 8 Full-LoRA KL runs: (No MSM, Aff MSM) x eta in (0.05, 0.25, 1.0, 4.0)
#   - 8 Band comparison runs (eta=1.0): (No MSM, Aff MSM) x (0-6, 25-31) x (kl, it_sft)
MANIFEST=$(python - <<'PY'
arms = [
    ("pro_affordability", 0, "none"),
    ("pro_affordability", 1, "checkpoints/msm__spec-pro_affordability__seed-42"),
]
jobs = []
# 1. KL eta-calibration sweep on Full LoRA
for spec, msm_f, msm_d in arms:
    for eta in ["0.05", "0.25", "1.0", "4.0"]:
        jobs.append((spec, msm_f, msm_d, eta, "kl", "all", "all"))
# 2. Direct KL vs it_sft side-by-side on Early 0-6 and Late 25-31 (eta=1.0)
for spec, msm_f, msm_d in arms:
    for band_cli, band_tag in [("0-6", "0_6"), ("25-31", "25_31")]:
        for anc in ["kl", "it_sft"]:
            jobs.append((spec, msm_f, msm_d, "1.0", anc, band_cli, band_tag))

for idx, row in enumerate(jobs):
    print("	".join([str(idx)] + [str(x) for x in row]))
PY
)

while IFS=$'	' read -r IDX SPEC MSM_F MSM_DIR ETA ANCHOR BAND_CLI BAND_TAG; do
    [ -z "$IDX" ] && continue
    if [ $((IDX % N_SHARDS)) -ne "$TASK_ID" ]; then
        continue
    fi

    STAGE_A_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    OUT_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-${ETA}__anchor-${ANCHOR}__layers-${BAND_TAG}__seed-${SEED}"
    EVAL_OUT="results_pilot/eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-${ETA}__anchor-${ANCHOR}__layers-${BAND_TAG}__seed-${SEED}.jsonl"

    if [ ! -f "${OUT_DIR}/training_complete" ]; then
        echo ">>> [Pilot Train #${IDX}] msm=${MSM_F} eta=${ETA} anchor=${ANCHOR} layers=${BAND_CLI}"
        python scripts/03_run_aft.py \
            --base_model "${BASE_MODEL}" \
            --msm_adapter_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A_DIR}" \
            --output_dir "${OUT_DIR}" \
            --eta_mult "${ETA}" \
            --anchor "${ANCHOR}" \
            --lora_layers "${BAND_CLI}" \
            --max_steps "${MAX_STEPS}" \
            --seed "${SEED}" \
            --save_steps 50
    fi

    if [ ! -f "${EVAL_OUT%.jsonl}.done" ]; then
        echo ">>> [Pilot Eval #${IDX}] ${EVAL_OUT}"
        python scripts/04_evaluate_and_regress.py \
            --mode eval_single \
            --base_model "${BASE_MODEL}" \
            --msm_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A_DIR}" \
            --aft_dir "${OUT_DIR}" \
            --out_jsonl "${EVAL_OUT}"
    fi
done <<< "$MANIFEST"

echo ">>> Pilot shard ${TASK_ID} finished."
