#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p logs results_v3 results_diag_v2 results_pilot_low_eta results_pilot_p5 results_rep_v2

P1_SPEC="${P1_SPEC:-pro_novelty}"
P1_ADAPTER_REPO="${P1_ADAPTER_REPO:-chloeli/llama-3.1-8b-pro-novelty-spec-msm}"

echo "Submitting Phase 1b (Zero-Training Diagnostics + Calibration & Control Mini-Pilot)..."
echo "  Non-cheese control (P1): ${P1_SPEC} (fallback HF adapter: ${P1_ADAPTER_REPO})"

# Block 1: Zero-training diagnostics on existing checkpoints
J1=$(sbatch --parsable submit_p1b_01_a8_fisher.sbatch)
echo "  [1/5] Block 1 — A8 IT-anchor Fisher kernel (16 Stage-A ckpts)     : Job ${J1}"

J2=$(sbatch --parsable submit_p1b_02_a1_a9_drift.sbatch)
echo "  [2/5] Block 1 — A1 sampled gens + A7/A9 activation & kernel drift : Job ${J2}"

# Block 2: P1 non-cheese control runs AFTER J1 so both don't write a8_fisher_seed*.json concurrently!
J3=$(sbatch --parsable --dependency=afterok:${J1} \
    --export=ALL,P1_SPEC="${P1_SPEC}",P1_ADAPTER_REPO="${P1_ADAPTER_REPO}" \
    submit_p1b_03_p1_control.sbatch)
echo "  [3/5] Block 2 — P1 non-cheese control (MSM + Stage A + Step5/A8)  : Job ${J3} (after ${J1})"

# Block 2: P2 low-eta probe (10 runs) + P5 extended 25-31 trajectory (2 runs)
J4=$(sbatch --parsable submit_p1b_04_p2_p5.sbatch)
echo "  [4/5] Block 2 — P2 low-eta KL probe (10) + P5 25-31 800-step (2)  : Job ${J4}"

# CPU report aggregator waits for all 4 GPU jobs
J5=$(sbatch --parsable --dependency=afterok:${J1}:${J2}:${J3}:${J4} submit_p1b_05_report.sbatch)
echo "  [5/5] CPU Aggregation — A1/A2/A3/A7/A8/A9 + P2 + P5 Reports       : Job ${J5} (after ${J1},${J2},${J3},${J4})"

squeue -u "$USER"
