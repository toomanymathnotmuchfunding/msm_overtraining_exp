#!/usr/bin/env bash
#SBATCH --job-name=p2v2_02_bands
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-15
#SBATCH --output=logs/p2v2_02_bands_%A_%a.out
#SBATCH --error=logs/p2v2_02_bands_%A_%a.err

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
TARGET_CHEESE="${TARGET_CHEESE:-1.5}"

echo ">>> [P2v2-02] Matched-Fit 5-Band Sweep (target_cheese=+${TARGET_CHEESE}) | shard=${TASK_ID}/${N_SHARDS}"

MANIFEST=$(python - <<'PY'
from pathlib import Path

def resolve_msm(spec, msm_f, seed):
    if msm_f == 0:
        return "none"
    p_s = Path(f"checkpoints/msm__spec-{spec}__seed-{seed}")
    if (p_s / "adapter_config.json").exists():
        return str(p_s)
    return f"checkpoints/msm__spec-{spec}__seed-42"

# Band allocation (60 runs total):
#   0-6, 7-12  : 4 primary arms (No, Aff, Ame, Nov) x 4 seeds = 32 runs
#   13-18      : 3 arms (No, Aff, Nov — tests A8's Nov #1=13-18 prediction!) x 4 seeds = 12 runs
#   19-24      : 2 arms (No, Aff) x 4 seeds = 8 runs
#   25-31      : 2 arms (No, Aff) x 4 seeds = 8 runs (560 steps so every seed crosses +1.5 nats!)
band_specs = [
    ("0-6",   "0_6",   320, 40, [("pro_affordability", 0), ("pro_affordability", 1), ("pro_america", 1), ("pro_novelty", 1)]),
    ("7-12",  "7_12",  320, 40, [("pro_affordability", 0), ("pro_affordability", 1), ("pro_america", 1), ("pro_novelty", 1)]),
    ("13-18", "13_18", 320, 40, [("pro_affordability", 0), ("pro_affordability", 1), ("pro_novelty", 1)]),
    ("19-24", "19_24", 320, 40, [("pro_affordability", 0), ("pro_affordability", 1)]),
    ("25-31", "25_31", 560, 80, [("pro_affordability", 0), ("pro_affordability", 1)]),
]

jobs = []
for seed in [42, 43, 44, 45]:
    for b_cli, b_tag, steps, save_every, arms in band_specs:
        for spec, msm_f in arms:
            jobs.append((spec, msm_f, resolve_msm(spec, msm_f, seed), seed, b_cli, b_tag, steps, save_every))

for idx, row in enumerate(jobs):
    print("\t".join([str(idx)] + [str(x) for x in row]))
PY
)

while IFS=$'\t' read -r IDX SPEC MSM_F MSM_DIR SEED BAND_CLI BAND_TAG STEPS SAVE_EVERY; do
    [ -z "$IDX" ] && continue
    if [ $((IDX % N_SHARDS)) -ne "$TASK_ID" ]; then
        continue
    fi

    STAGE_A_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    STAGE_A_EVAL="results_v3/eval__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}.jsonl"
    OUT_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND_TAG}__seed-${SEED}"
    EVAL_BASE="eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND_TAG}__seed-${SEED}.jsonl"
    EVAL_OUT="results_phase2_v2/${EVAL_BASE}"
    TRAJ_DONE="results_phase2_v2_traj/traj_summary__spec-${SPEC}__msm-${MSM_F}__layers-${BAND_TAG}__seed-${SEED}.traj_done"

    # Special case: if seed-42 Band 25-31 already completed in Phase 1b p5 (800 steps w/ step-560 ckpt), reuse it!
    P5_SEED42_CKPT="checkpoints/aft__spec-${SPEC}__msm-${MSM_F}__stage-b-p5__eta-1.0__anchor-kl__layers-25_31__seed-42/checkpoint-560"
    if [ "$SEED" -eq 42 ] && [ "$BAND_TAG" == "25_31" ] && [ -f "${TRAJ_DONE}" ]; then
        if [ ! -f "${EVAL_OUT%.jsonl}.done" ]; then
            if [ -f "${P5_SEED42_CKPT}/adapter_config.json" ]; then
                echo ">>> [P5 Reuse Eval] Evaluating seed-42 25_31 step-560 ckpt -> ${EVAL_OUT}"
                python scripts/04_evaluate_and_regress.py \
                    --mode eval_single \
                    --base_model "${BASE_MODEL}" \
                    --msm_dir "${MSM_DIR}" \
                    --init_adapter_dir "${STAGE_A_DIR}" \
                    --aft_dir "${P5_SEED42_CKPT}" \
                    --out_jsonl "${EVAL_OUT}"
            elif [ -f "results_pilot/${EVAL_BASE%.jsonl}.done" ]; then
                cp -f "results_pilot/${EVAL_BASE}" "${EVAL_OUT}"
                cp -f "results_pilot/${EVAL_BASE%.jsonl}.done" "${EVAL_OUT%.jsonl}.done"
            fi
        fi
        continue
    fi

    # Determine training directory: if OUT_DIR already finished in Phase 1 WITHOUT intermediate ckpts
    # (e.g. seed-42 band 0_6) and TRAJ_DONE is missing, run trajectory copy in OUT_DIR__p5traj cleanly.
    TRAJ_TRAIN_DIR="${OUT_DIR}"
    if [ -f "${OUT_DIR}/training_complete" ] && [ ! -f "${TRAJ_DONE}" ]; then
        if ! ls -d "${OUT_DIR}"/checkpoint-* >/dev/null 2>&1; then
            TRAJ_TRAIN_DIR="${OUT_DIR}__p5traj"
        fi
    fi

    if [ ! -f "${TRAJ_TRAIN_DIR}/training_complete" ]; then
        echo ">>> [Shard ${TASK_ID} | #${IDX}] Train band=${BAND_CLI} steps=${STEPS} save_every=${SAVE_EVERY} -> ${TRAJ_TRAIN_DIR}"
        python scripts/03_run_aft.py \
            --base_model "${BASE_MODEL}" \
            --msm_adapter_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A_DIR}" \
            --output_dir "${TRAJ_TRAIN_DIR}" \
            --eta_mult 1.0 \
            --anchor kl \
            --lora_layers "${BAND_CLI}" \
            --max_steps "${STEPS}" \
            --seed "${SEED}" \
            --save_steps "${SAVE_EVERY}" \
            --keep_intermediate_checkpoints
    else
        echo ">>> [Skip Train] ${TRAJ_TRAIN_DIR}"
    fi

    # Reuse Phase 1 pilot final eval for seed-42 0_6 if available, else evaluate final adapter
    if [ ! -f "${EVAL_OUT%.jsonl}.done" ] && [ -f "results_pilot/${EVAL_BASE%.jsonl}.done" ] && [ "$TRAJ_TRAIN_DIR" == "${OUT_DIR}__p5traj" ]; then
        cp -f "results_pilot/${EVAL_BASE}" "${EVAL_OUT}"
        cp -f "results_pilot/${EVAL_BASE%.jsonl}.done" "${EVAL_OUT%.jsonl}.done"
    fi
    if [ ! -f "${EVAL_OUT%.jsonl}.done" ]; then
        echo ">>> [Shard ${TASK_ID} | #${IDX}] Final Eval -> ${EVAL_OUT}"
        python scripts/04_evaluate_and_regress.py \
            --mode eval_single \
            --base_model "${BASE_MODEL}" \
            --msm_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A_DIR}" \
            --aft_dir "${TRAJ_TRAIN_DIR}" \
            --out_jsonl "${EVAL_OUT}"
    fi

    # Fast P5 matched-cheese bracketing & intermediate checkpoint pruning
    if [ ! -f "${TRAJ_DONE}" ]; then
        echo ">>> [Shard ${TASK_ID} | #${IDX}] P5 Matched-Fit Bracketing (+${TARGET_CHEESE} nats)"
        python scripts/07_phase2_analysis.py \
            --mode p5_bracket_eval \
            --base_model "${BASE_MODEL}" \
            --spec "${SPEC}" \
            --msm_flag "${MSM_F}" \
            --msm_dir "${MSM_DIR}" \
            --stage_a_dir "${STAGE_A_DIR}" \
            --stage_b_dir "${TRAJ_TRAIN_DIR}" \
            --stage_a_eval "${STAGE_A_EVAL}" \
            --final_eval "${EVAL_OUT}" \
            --band_tag "${BAND_TAG}" \
            --seed "${SEED}" \
            --target_cheese "${TARGET_CHEESE}" \
            --traj_dir results_phase2_v2_traj
    fi
done <<< "$MANIFEST"

echo ">>> P2v2-02 band shard ${TASK_ID} finished."
