#!/usr/bin/env bash
set -euo pipefail
cd /orcd/home/002/ericgao/msm_overtraining_exp

JB1A=$(sbatch --parsable slurm/batch1/submit_b1a_r1_r4.sbatch)
JB1B=$(sbatch --parsable slurm/batch1/submit_b1b_dense_all.sbatch)
JB1C=$(sbatch --parsable slurm/batch1/submit_b1c_r3_p7.sbatch)
JB1D=$(sbatch --parsable --dependency=afterok:${JB1A} slurm/batch1/submit_b1d_capability.sbatch)
JB1E=$(sbatch --parsable --dependency=afterok:${JB1A},afterok:${JB1B},afterok:${JB1C},afterok:${JB1D} slurm/batch1/submit_b1e_report.sbatch)

cat <<SUMMARY
Submitted Batch 1 ICML 2027 follow-up DAG:
  B1a R1 (17_27) + R4 (7_18, 11_21) + A1 + Drift : ${JB1A}
  B1b Dense all@1.0 matched-fit curves           : ${JB1B}
  B1c R3 constant-LR (2e-5) + Full-seed P7       : ${JB1C}
  B1d Non-anchor capability (HellaSwag + GSM8K)  : ${JB1D} (after ${JB1A})
  B1e Master Batch 1 Report Bundle               : ${JB1E} (after B1a-d)

Outputs:
  results_batch1/batch1_all_reports.md
  results_batch1/unparsed_a1_audit/{llama,qwen}_unparsed_100.csv
SUMMARY
