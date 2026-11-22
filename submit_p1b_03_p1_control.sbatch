#!/usr/bin/env bash
#SBATCH --job-name=p1b_03_p1_msm
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/p1b_03_p1_msm_%A_%a.out
#SBATCH --error=logs/p1b_03_p1_msm_%A_%a.err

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


P1_SPEC="${P1_SPEC:-pro_novelty}"
P1_ADAPTER_REPO="${P1_ADAPTER_REPO:-chloeli/llama-3.1-8b-pro-novelty-spec-msm}"
SEEDS=(42 43 44 45)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

# Task 0 probes HF and writes data/.p1_control_mode; tasks 1-3 wait briefly if needed
if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
    python scripts/01c_setup_noncheese_control.py \
        --spec "${P1_SPEC}" \
        --data_dir data \
        --hf_adapter_repo "${P1_ADAPTER_REPO}" \
        --status_file data/.p1_control_mode
else
    for _ in $(seq 1 60); do
        [ -f data/.p1_control_mode ] && break
        sleep 3
    done
fi

MODE=$(grep '^mode=' data/.p1_control_mode | head -n1 | cut -d= -f2)
echo ">>> [Block 2 | P1] spec=${P1_SPEC} mode=${MODE} seed=${SEED}"

if [ "${MODE}" == "local_train" ]; then
    MSM_DIR="checkpoints/msm__spec-${P1_SPEC}__seed-${SEED}"
    python scripts/02_run_msm.py \
        --base_model "${BASE_MODEL}" \
        --spec "${P1_SPEC}" \
        --data_dir data \
        --output_dir "${MSM_DIR}" \
        --seed "${SEED}" \
        --save_steps 50
else
    MSM_DIR="checkpoints/msm__spec-${P1_SPEC}__seed-42"
    if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
        python scripts/02_run_msm.py \
            --base_model "${BASE_MODEL}" \
            --spec "${P1_SPEC}" \
            --output_dir "${MSM_DIR}" \
            --seed 42 \
            --use_pretrained_hf \
            --hf_adapter_repo "${P1_ADAPTER_REPO}"
    else
        for _ in $(seq 1 120); do
            [ -f "${MSM_DIR}/training_complete" ] && break
            sleep 5
        done
    fi
fi

# Train Stage A (+IT) for P1 control on this seed
STAGE_A_DIR="checkpoints/aft__spec-${P1_SPEC}__msm-1__stage-a__seed-${SEED}"
EVAL_OUT="results_v3/eval__spec-${P1_SPEC}__msm-1__stage-a__seed-${SEED}.jsonl"

if [ ! -f "${STAGE_A_DIR}/training_complete" ]; then
    python scripts/03_run_aft.py \
        --base_model "${BASE_MODEL}" \
        --msm_adapter_dir "${MSM_DIR}" \
        --init_adapter_dir none \
        --output_dir "${STAGE_A_DIR}" \
        --no_cheese \
        --lora_layers all \
        --seed "${SEED}" \
        --save_steps 50
fi

if [ ! -f "${EVAL_OUT%.jsonl}.done" ]; then
    python scripts/04_evaluate_and_regress.py \
        --mode eval_single \
        --base_model "${BASE_MODEL}" \
        --msm_dir "${MSM_DIR}" \
        --init_adapter_dir none \
        --aft_dir "${STAGE_A_DIR}" \
        --out_jsonl "${EVAL_OUT}"
fi

# Run Step 5 (updates rep_summary_seed*.json with P1 arm) & A8 IT-Fisher kernel for P1 arm
python scripts/05_analyze_representations.py \
    --mode extract_stage_a \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir checkpoints \
    --data_dir data \
    --results_dir results_v3 \
    --out_dir results_rep_v2 \
    --sketch_dim 4096 \
    --peak_layer 12 \
    --seed "${SEED}"

python scripts/06_phase1b_diagnostics.py \
    --mode a8_fisher_kernel \
    --base_model "${BASE_MODEL}" \
    --checkpoints_dir checkpoints \
    --data_dir data \
    --out_dir results_diag_v2 \
    --n_it_prompts 256 \
    --it_max_len 512 \
    --sketch_dim 4096 \
    --only_spec "${P1_SPEC}" \
    --seed "${SEED}"
