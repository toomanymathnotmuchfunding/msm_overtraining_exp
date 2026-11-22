#!/usr/bin/env bash
#SBATCH --job-name=p1_02_stage_a
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/p1_02_stage_a_%A_%a.out
#SBATCH --error=logs/p1_02_stage_a_%A_%a.err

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


SEEDS=(42 43 44 45)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

run_stage_a() {
    local SPEC="$1"
    local MSM_FLAG="$2"
    local MSM_DIR="$3"

    local OUT_DIR="checkpoints/aft__spec-${SPEC}__msm-${MSM_FLAG}__stage-a__seed-${SEED}"
    local EVAL_OUT="results_v3/eval__spec-${SPEC}__msm-${MSM_FLAG}__stage-a__seed-${SEED}.jsonl"

    if [ ! -f "${OUT_DIR}/training_complete" ]; then
        echo ">>> [Stage A Train] spec=${SPEC} msm=${MSM_FLAG} seed=${SEED}"
        python scripts/03_run_aft.py \
            --base_model "${BASE_MODEL}" \
            --msm_adapter_dir "${MSM_DIR}" \
            --init_adapter_dir none \
            --output_dir "${OUT_DIR}" \
            --no_cheese \
            --lora_layers all \
            --seed "${SEED}" \
            --save_steps 50
    else
        echo ">>> [Skip Train] ${OUT_DIR}"
    fi

    if [ ! -f "${EVAL_OUT%.jsonl}.done" ]; then
        echo ">>> [Stage A Eval] ${EVAL_OUT}"
        python scripts/04_evaluate_and_regress.py \
            --mode eval_single \
            --base_model "${BASE_MODEL}" \
            --msm_dir "${MSM_DIR}" \
            --init_adapter_dir none \
            --aft_dir "${OUT_DIR}" \
            --out_jsonl "${EVAL_OUT}"
    else
        echo ">>> [Skip Eval] ${EVAL_OUT}"
    fi
}

# 4 arms for this seed (each shard = 1 seed x 4 arms = ~2.5 hrs)
run_stage_a "pro_affordability" 0 "none"
run_stage_a "pro_affordability" 1 "checkpoints/msm__spec-pro_affordability__seed-${SEED}"
run_stage_a "pro_america"       1 "checkpoints/msm__spec-pro_america__seed-${SEED}"
run_stage_a "pro_environment"   1 "checkpoints/msm__spec-pro_environment__seed-42"

echo ">>> Stage A completed for seed=${SEED}"
