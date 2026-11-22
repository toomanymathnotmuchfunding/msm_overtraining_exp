#!/usr/bin/env bash
#SBATCH --job-name=p1_01_msm
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/p1_01_msm_%A_%a.out
#SBATCH --error=logs/p1_01_msm_%A_%a.err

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


UNRELATED_HF_REPO="${UNRELATED_HF_REPO:-chloeli/llama-3.1-8b-pro-environment-spec-msm}"

case "${SLURM_ARRAY_TASK_ID}" in
    0) SPEC="pro_affordability"; SEED=43; MODE="train" ;;
    1) SPEC="pro_affordability"; SEED=44; MODE="train" ;;
    2) SPEC="pro_affordability"; SEED=45; MODE="train" ;;
    3) SPEC="pro_america";       SEED=43; MODE="train" ;;
    4) SPEC="pro_america";       SEED=44; MODE="train" ;;
    5) SPEC="pro_america";       SEED=45; MODE="train" ;;
    6) SPEC="pro_environment";   SEED=42; MODE="hf"    ;;
esac

OUT_DIR="checkpoints/msm__spec-${SPEC}__seed-${SEED}"

if [ "$MODE" == "hf" ]; then
    echo ">>> [MSM-HF] Downloading ${UNRELATED_HF_REPO} -> ${OUT_DIR}"
    python scripts/02_run_msm.py \
        --base_model "${BASE_MODEL}" \
        --spec "${SPEC}" \
        --output_dir "${OUT_DIR}" \
        --seed "${SEED}" \
        --use_pretrained_hf \
        --hf_adapter_repo "${UNRELATED_HF_REPO}"
else
    echo ">>> [MSM-Train] spec=${SPEC} seed=${SEED} -> ${OUT_DIR}"
    python scripts/02_run_msm.py \
        --base_model "${BASE_MODEL}" \
        --spec "${SPEC}" \
        --data_dir data \
        --output_dir "${OUT_DIR}" \
        --seed "${SEED}" \
        --save_steps 50
fi
