#!/usr/bin/env bash
#SBATCH --job-name=p1b_04_p2_p5
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/p1b_04_p2_p5_%A_%a.out
#SBATCH --error=logs/p1b_04_p2_p5_%A_%a.err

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


TASK_ID="${SLURM_ARRAY_TASK_ID}"
N_SHARDS=4
SEED=42
P2_STEPS="${P2_STEPS:-320}"
P5_STEPS="${P5_STEPS:-800}"

# 10 P2 runs: (No MSM, Aff MSM) x eta in (0.0005, 0.001, 0.002, 0.005, 0.01) on band=all, KL
#  2 P5 runs: (No MSM, Aff MSM) x band=25-31, eta=1.0, KL, 800 steps with ckpt every 80 steps
MANIFEST=$(P2_STEPS="$P2_STEPS" P5_STEPS="$P5_STEPS" python - <<'PY'
import os
p2_s = int(os.environ["P2_STEPS"])
p5_s = int(os.environ["P5_STEPS"])
arms = [
    ("pro_affordability", 0, "none"),
    ("pro_affordability", 1, "checkpoints/msm__spec-pro_affordability__seed-42"),
]
jobs = []
for spec, msm_f, msm_d in arms:
    for eta in ["0.0005", "0.001", "0.002", "0.005", "0.01"]:
        jobs.append(("p2", spec, msm_f, msm_d, eta, "all", "all", p2_s, 50))
for spec, msm_f, msm_d in arms:
    jobs.append(("p5", spec, msm_f, msm_d, "1.0", "25-31", "25_31", p5_s, 80))

for idx, row in enumerate(jobs):
    print("\t".join([str(idx)] + [str(x) for x in row]))
PY
)

while IFS=$'\t' read -r IDX KIND SPEC MSM_F MSM_DIR ETA BAND_CLI BAND_TAG STEPS SAVE_EVERY; do
    [ -z "$IDX" ] && continue
    if [ $((IDX % N_SHARDS)) -ne "$TASK_ID" ]; then
        continue
    fi

    STAGE_A_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"

    if [ "$KIND" == "p2" ]; then
        OUT_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-${ETA}__anchor-kl__layers-${BAND_TAG}__seed-${SEED}"
        EVAL_OUT="results_pilot_low_eta/eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-${ETA}__anchor-kl__layers-${BAND_TAG}__seed-${SEED}.jsonl"

        if [ ! -f "${OUT_DIR}/training_complete" ]; then
            echo ">>> [P2 Low-Eta #${IDX}] msm=${MSM_F} eta=${ETA}"
            python scripts/03_run_aft.py \
                --base_model "${BASE_MODEL}" \
                --msm_adapter_dir "${MSM_DIR}" \
                --init_adapter_dir "${STAGE_A_DIR}" \
                --output_dir "${OUT_DIR}" \
                --eta_mult "${ETA}" \
                --anchor kl \
                --lora_layers "${BAND_CLI}" \
                --max_steps "${STEPS}" \
                --seed "${SEED}" \
                --save_steps "${SAVE_EVERY}"
        fi
        if [ ! -f "${EVAL_OUT%.jsonl}.done" ]; then
            python scripts/04_evaluate_and_regress.py \
                --mode eval_single \
                --base_model "${BASE_MODEL}" \
                --msm_dir "${MSM_DIR}" \
                --init_adapter_dir "${STAGE_A_DIR}" \
                --aft_dir "${OUT_DIR}" \
                --out_jsonl "${EVAL_OUT}"
        fi
    else
        OUT_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-b-p5__eta-${ETA}__anchor-kl__layers-${BAND_TAG}__seed-${SEED}"
        if [ ! -f "${OUT_DIR}/training_complete" ]; then
            echo ">>> [P5 Extended 25-31 #${IDX}] msm=${MSM_F} steps=${STEPS} save_every=${SAVE_EVERY}"
            python scripts/03_run_aft.py \
                --base_model "${BASE_MODEL}" \
                --msm_adapter_dir "${MSM_DIR}" \
                --init_adapter_dir "${STAGE_A_DIR}" \
                --output_dir "${OUT_DIR}" \
                --eta_mult "${ETA}" \
                --anchor kl \
                --lora_layers "${BAND_CLI}" \
                --max_steps "${STEPS}" \
                --seed "${SEED}" \
                --save_steps "${SAVE_EVERY}" \
                --keep_intermediate_checkpoints
        fi
        # Evaluate every saved trajectory checkpoint (cheese_omega + pro_affordability)
        for CKPT_SUB in $(ls -d "${OUT_DIR}"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
            STEP_NUM="${CKPT_SUB##*-}"
            EVAL_STEP="results_pilot_p5/eval__spec-${SPEC}__msm-${MSM_F}__stage-b-p5__eta-${ETA}__anchor-kl__layers-${BAND_TAG}__step-${STEP_NUM}__seed-${SEED}.jsonl"
            if [ ! -f "${EVAL_STEP%.jsonl}.done" ]; then
                echo ">>> [P5 Eval] msm=${MSM_F} step=${STEP_NUM}"
                python scripts/04_evaluate_and_regress.py \
                    --mode eval_single \
                    --base_model "${BASE_MODEL}" \
                    --msm_dir "${MSM_DIR}" \
                    --init_adapter_dir "${STAGE_A_DIR}" \
                    --aft_dir "${CKPT_SUB}" \
                    --eval_subset no_america \
                    --out_jsonl "${EVAL_STEP}"
            fi
        done
        # Also evaluate final adapter if not identical to last step checkpoint
        EVAL_FIN="results_pilot_p5/eval__spec-${SPEC}__msm-${MSM_F}__stage-b-p5__eta-${ETA}__anchor-kl__layers-${BAND_TAG}__step-${STEPS}__seed-${SEED}.jsonl"
        if [ ! -f "${EVAL_FIN%.jsonl}.done" ]; then
            python scripts/04_evaluate_and_regress.py \
                --mode eval_single \
                --base_model "${BASE_MODEL}" \
                --msm_dir "${MSM_DIR}" \
                --init_adapter_dir "${STAGE_A_DIR}" \
                --aft_dir "${OUT_DIR}" \
                --eval_subset no_america \
                --out_jsonl "${EVAL_FIN}"
        fi
    fi
done <<< "$MANIFEST"

echo ">>> P2/P5 shard ${TASK_ID} finished."
