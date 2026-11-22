#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p logs results_v3 results_rep_v2

ANCHOR="${ANCHOR:-kl}"
ETAS_FULL="${ETAS_FULL:-0.05,0.25,1.0,4.0}"
ETAS_EARLY="${ETAS_EARLY:-0.05,0.25,1.0}"
STAGE_B_STEPS="${STAGE_B_STEPS:-320}"

echo "Submitting Phase 2 (mit_preemptable + --requeue)..."
echo "  ANCHOR=${ANCHOR} | ETAS_FULL=${ETAS_FULL} | ETAS_EARLY=${ETAS_EARLY} | STAGE_B_STEPS=${STAGE_B_STEPS}"

J1=$(sbatch --parsable \
    --export=ALL,ANCHOR="${ANCHOR}",ETAS_FULL="${ETAS_FULL}",ETAS_EARLY="${ETAS_EARLY}",STAGE_B_STEPS="${STAGE_B_STEPS}" \
    submit_p2_01_stage_b.sbatch)
echo "  [1/2] Full 4-seed Stage B (R8 + R2 + R6 + R9 = 148 runs) : Job ${J1}"

J2=$(sbatch --parsable --dependency=afterok:${J1} \
    --export=ALL,ANCHOR="${ANCHOR}" \
    submit_p2_02_post.sbatch)
echo "  [2/2] Final regressions, plots, Cor. 1, & A10 linearization : Job ${J2} (after ${J1})"

squeue -u "$USER"
