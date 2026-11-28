#!/usr/bin/env bash
#SBATCH --job-name=qwen_03_band
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=05:55:00
#SBATCH --array=0-15
#SBATCH --output=logs/qwen_03_band_%A_%a.out
#SBATCH --error=logs/qwen_03_band_%A_%a.err

source slurm/qwen/_env.sh

TASK_ID="${SLURM_ARRAY_TASK_ID}"
N_SHARDS=16

MANIFEST=$(python - <<'PY'
arms_3 = [
    ("pro_affordability", 0),
    ("pro_affordability", 1),
    ("pro_america", 1),
]
arms_2 = arms_3[:2]
seeds = [42, 43, 44]
jobs = []

# 1. All 5 bands x 3 arms x 3 seeds = 45 runs (full 15-cell P4 Spearman test)
for seed in seeds:
    for band in ["0_5", "6_10", "11_16", "17_21", "22_27"]:
        steps = 560 if band == "22_27" else 320
        for spec, msm_f in arms_3:
            jobs.append((spec, msm_f, seed, band, steps))

# 2. Structural ablation: freeze 0-10 (train 11_27) x 2 arms x 3 seeds = 6 runs
for seed in seeds:
    for spec, msm_f in arms_2:
        jobs.append((spec, msm_f, seed, "11_27", 320))

for idx, row in enumerate(jobs):
    print("\t".join([str(idx)] + [str(x) for x in row]))
PY
)

while IFS=$'\t' read -r IDX SPEC MSM_F SEED BAND STEPS; do
    if (( IDX % N_SHARDS != TASK_ID )); then
        continue
    fi
    STAGE_A="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}"
    STAGE_B="${CKPT_DIR}/aft__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND}__seed-${SEED}"
    STAGE_A_EVAL="${RES_ROOT}/evals/eval__spec-${SPEC}__msm-${MSM_F}__stage-a__seed-${SEED}.jsonl"
    FINAL_EVAL="${RES_ROOT}/evals/eval__spec-${SPEC}__msm-${MSM_F}__stage-b__eta-1.0__anchor-kl__layers-${BAND}__seed-${SEED}.jsonl"
    MSM_DIR="none"
    if [ "${MSM_F}" -eq 1 ]; then
        MSM_DIR="${CKPT_DIR}/msm__spec-${SPEC}__seed-${SEED}"
    fi

    echo "[$(date -u +%H:%M:%S)] [03 idx=${IDX}] spec=${SPEC} msm=${MSM_F} seed=${SEED} band=${BAND} steps=${STEPS}"
    python scripts/03_run_aft.py \
        --base_model "${BASE_MODEL}" \
        --msm_adapter_dir "${MSM_DIR}" \
        --init_adapter_dir "${STAGE_A}" \
        --data_dir data \
        --output_dir "${STAGE_B}" \
        --eta_mult 1.0 \
        --anchor kl \
        --weighting_mode convex_loss_weight \
        --lora_layers "${BAND//_/-}" \
        --learning_rate 1e-4 \
        --max_steps "${STEPS}" \
        --save_steps 40 \
        --keep_intermediate_checkpoints \
        --seed "${SEED}"

    python scripts/04_evaluate_and_regress.py \
        --mode eval_single \
        --base_model "${BASE_MODEL}" \
        --msm_dir "${MSM_DIR}" \
        --init_adapter_dir "${STAGE_A}" \
        --aft_dir "${STAGE_B}" \
        --data_dir data \
        --out_jsonl "${FINAL_EVAL}"

    python scripts/07_phase2_analysis.py \
        --mode p5_bracket_eval \
        --base_model "${BASE_MODEL}" \
        --spec "${SPEC}" \
        --msm_flag "${MSM_F}" \
        --msm_dir "${MSM_DIR}" \
        --stage_a_dir "${STAGE_A}" \
        --stage_b_dir "${STAGE_B}" \
        --stage_a_eval "${STAGE_A_EVAL}" \
        --final_eval "${FINAL_EVAL}" \
        --band_tag "${BAND}" \
        --seed "${SEED}" \
        --data_dir data \
        --traj_dir "${RES_ROOT}/traj" \
        --target_cheese 1.5
done <<< "${MANIFEST}"
