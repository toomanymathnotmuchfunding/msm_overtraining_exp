#!/usr/bin/env bash
#SBATCH --job-name=qwen_02_full
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-11
#SBATCH --output=logs/qwen_02_full_%A_%a.out
#SBATCH --error=logs/qwen_02_full_%A_%a.err

source slurm/qwen/_env.sh

TASK_ID="${SLURM_ARRAY_TASK_ID}"
N_SHARDS=12

MANIFEST=$(python - <<'PY'
arms_3 = [
    ("pro_affordability", 0),
    ("pro_affordability", 1),
    ("pro_america", 1),
]
arms_2 = arms_3[:2]
seeds = [42, 43, 44]
jobs = []

# 1. Full-LoRA KL 4-eta sweep: 3 arms x 3 seeds x 4 etas = 36 runs
for seed in seeds:
    for spec, msm_f in arms_3:
        for eta in ["0.005", "0.05", "1.0", "4.0"]:
            jobs.append((spec, msm_f, seed, eta, "kl", "all", "1e-4", 320, "stage-b", 1))

# 2. P8 Anchor check (it_sft at eta=1.0): 2 arms x 3 seeds = 6 runs
for seed in seeds:
    for spec, msm_f in arms_2:
        jobs.append((spec, msm_f, seed, "1.0", "it_sft", "all", "1e-4", 320, "stage-b", 1))

# 3. P7 Low-LR linearization (seeds 42, 43; lr=2e-5; 60 steps): 2 arms x 2 seeds = 4 runs
for seed in [42, 43]:
    for spec, msm_f in arms_2:
        jobs.append((spec, msm_f, seed, "1.0", "kl", "all", "2e-5", 60, "stage-b-lin", 0))

for idx, row in enumerate(jobs):
    print("\t".join([str(idx)] + [str(x) for x in row]))
PY
)

while IFS=$'\t' read -r IDX SPEC MSM_F SEED ETA ANC BAND LR STEPS STAG DO_EVAL; do
    if (( IDX % N_SHARDS != TASK_ID )); then
        continue
    fi
    STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__${STAG}__eta-${ETA}__anchor-${ANC}__layers-${BAND}__seed-${SEED}"
    MSM_DIR="none"
    if [ "${MSM_F}" -eq 1 ]; then
        MSM_DIR="${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}"
    fi

    echo "[$(date -u +%H:%M:%S)] [02 idx=${IDX}] spec=${SPEC} msm=${MSM_F} seed=${SEED} eta=${ETA} anc=${ANC} stag=${STAG}"
    python scripts/03_run_aft.py \
        --base_model "${BASE_MODEL}" \
        --msm_adapter_dir "${MSM_DIR}" \
        --init_adapter_dir "${STAGE_A}" \
        --data_dir data \
        --output_dir "${STAGE_B}" \
        --eta_mult "${ETA}" \
        --anchor "${ANC}" \
        --weighting_mode convex_loss_weight \
        --lora_layers "${BAND//_/-}" \
        --learning_rate "${LR}" \
        --max_steps "${STEPS}" \
        --save_steps 80 \
        --seed "${SEED}"

    if [ "${DO_EVAL}" -eq 1 ]; then
        OUT_JSONL="${RES_ROOT}/evals/eval__spec-${SPEC}__msm-${MSM_F}__${STAG}__eta-${ETA}__anchor-${ANC}__layers-${BAND}__seed-${SEED}.jsonl"
        python scripts/04_evaluate_and_regress.py \
            --mode eval_single \
            --base_model "${BASE_MODEL}" \
            --msm_dir "${MSM_DIR}" \
            --init_adapter_dir "${STAGE_A}" \
            --aft_dir "${STAGE_B}" \
            --data_dir data \
            --out_jsonl "${OUT_JSONL}"
    fi
done <<< "${MANIFEST}"
