#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p logs results_phase2_v2 results_phase2_v2_traj results_phase2_v2_lin results_phase2_v2_drift results_phase2_v2_summary

ETAS_FULL="${ETAS_FULL:-0.001,0.005,0.05,1.0,4.0}"
STAGE_B_STEPS="${STAGE_B_STEPS:-320}"
TARGET_CHEESE="${TARGET_CHEESE:-1.5}"

# Pre-flight checks: ensure Phase 1 + Phase 1b prerequisites exist
echo "Running Phase 2 v2 pre-flight checks..."
for SPEC_MSM in "pro_affordability__msm-0" "pro_affordability__msm-1" "pro_america__msm-1" "pro_novelty__msm-1"; do
    for SEED in 42 43 44 45; do
        SA="checkpoints/aft__spec-${SPEC_MSM}__stage-a__seed-${SEED}/training_complete"
        if [ ! -f "$SA" ]; then
            echo "[ERROR] Missing Stage-A checkpoint: $SA"
            exit 1
        fi
    done
done
if [ ! -f "results_diag_v2/a8_predicted_band_ranking.json" ]; then
    echo "[WARN] results_diag_v2/a8_predicted_band_ranking.json not found — P4 rank test will wait for it."
fi

# Convert existing Phase 1b seed-42 Band 25-31 P5 trajectory so Job 2 reuses it immediately (zero re-training)
if [ -d "results_pilot_p5" ]; then
    python3 scripts/07_phase2_analysis.py --mode p5_from_pilot --target_cheese "${TARGET_CHEESE}" --traj_dir results_phase2_v2_traj || true
fi

echo "Submitting Phase 2 v2 (mit_preemptable + --requeue, all jobs <= 05:55:00)..."
echo "  ETAS_FULL=${ETAS_FULL} | STAGE_B_STEPS=${STAGE_B_STEPS} | TARGET_CHEESE=+${TARGET_CHEESE}"

J1=$(sbatch --parsable \
    --export=ALL,ETAS_FULL="${ETAS_FULL}",STAGE_B_STEPS="${STAGE_B_STEPS}" \
    submit_p2v2_01_full_p8_p7.sbatch)
echo "  [1/4] Full-LoRA KL (80) + P8 it_sft (16) + P7 low-LR (8) : Job ${J1}"

J2=$(sbatch --parsable \
    --export=ALL,TARGET_CHEESE="${TARGET_CHEESE}" \
    submit_p2v2_02_bands_p5.sbatch)
echo "  [2/4] Matched-Fit 5-Band Sweep (60 runs, +${TARGET_CHEESE} nats)   : Job ${J2}"

J3=$(sbatch --parsable --dependency=afterok:${J1}:${J2} \
    submit_p2v2_03_post_gpu.sbatch)
echo "  [3/4] Post-GPU: P7 A10 Linearization (2s) + A7/A9 Drift  : Job ${J3} (after ${J1},${J2})"

J4=$(sbatch --parsable --dependency=afterok:${J3} \
    submit_p2v2_04_report.sbatch)
echo "  [4/4] CPU Master Reports + phase2_v2_all_reports.md      : Job ${J4} (after ${J3})"

squeue -u "$USER"
