#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p logs results_v3 results_pilot results_rep_v2

# Optional: keep large Step-5 cache on ~/orcd/pool if pool dir exists
if [ -d "$HOME/orcd/pool" ] && [ ! -e results_rep_v2/cache ]; then
    mkdir -p "$HOME/orcd/pool/msm_overtraining_exp/rep_cache_v2"
    ln -s "$HOME/orcd/pool/msm_overtraining_exp/rep_cache_v2" results_rep_v2/cache
fi

echo "Submitting Phase 1 (mit_preemptable + --requeue)..."
J1=$(sbatch --parsable submit_p1_01_msm.sbatch)
echo "  [1/5] MSM independent seeds + pro_environment HF pull : Job ${J1}"

J2=$(sbatch --parsable --dependency=afterok:${J1} submit_p1_02_stage_a.sbatch)
echo "  [2/5] Stage A shared full-LoRA IT (4 arms x 4 seeds)  : Job ${J2} (after ${J1})"

J3=$(sbatch --parsable --dependency=afterok:${J2} submit_p1_03_rep_a9.sbatch)
echo "  [3/5] Step 5 Stage-A kernels + A9 5-band predictions  : Job ${J3} (after ${J2})"

J4=$(sbatch --parsable --dependency=afterok:${J2} submit_p1_04_pilot.sbatch)
echo "  [4/5] 1-seed KL vs SFT calibration pilot (16 runs)    : Job ${J4} (after ${J2})"

J5=$(sbatch --parsable --dependency=afterok:${J3}:${J4} submit_p1_05_report.sbatch)
echo "  [5/5] Pilot report + timestamped A9 band ranking      : Job ${J5} (after ${J3},${J4})"

squeue -u "$USER"
