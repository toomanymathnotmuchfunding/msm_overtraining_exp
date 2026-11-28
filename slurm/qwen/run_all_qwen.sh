#!/usr/bin/env bash
set -euo pipefail
cd /orcd/home/002/ericgao/msm_overtraining_exp

# Reuse Gate-0 seed-42 evals and A8 results without recomputing
mkdir -p results_qwen/evals results_qwen/a8
cp -n results_qwen/gate0/evals/* results_qwen/evals/ 2>/dev/null || true
cp -n results_qwen/gate0/a8/a8_fisher_seed42.json results_qwen/a8/ 2>/dev/null || true

J1A=$(sbatch --parsable slurm/qwen/submit_qwen_01a_msm.sbatch)
J1B=$(sbatch --parsable --dependency=afterok:${J1A} slurm/qwen/submit_qwen_01b_stage_a.sbatch)
J1C=$(sbatch --parsable --dependency=afterok:${J1B} slurm/qwen/submit_qwen_01c_a8.sbatch)
J1D=$(sbatch --parsable --dependency=afterok:${J1C} slurm/qwen/submit_qwen_01d_a8_agg.sbatch)
J2=$(sbatch  --parsable --dependency=afterok:${J1D} slurm/qwen/submit_qwen_02_full_lora.sbatch)
J3=$(sbatch  --parsable --dependency=afterok:${J1D} slurm/qwen/submit_qwen_03_bands.sbatch)
J4=$(sbatch  --parsable --dependency=afterok:${J2},afterok:${J3} slurm/qwen/submit_qwen_04_diag.sbatch)
J5=$(sbatch  --parsable --dependency=afterok:${J4} slurm/qwen/submit_qwen_05_report.sbatch)

cat <<SUMMARY
Submitted full Qwen2.5-7B replication DAG:
  01a MSM (seeds 43-44)        : ${J1A}
  01b Stage-A + Eval (43-44)   : ${J1B}  (after ${J1A})
  01c A8 + Rep (42-44)         : ${J1C}  (after ${J1B})
  01d A8 Lock/Aggregate        : ${J1D}  (after ${J1C})
  02  Full-LoRA + P8 + P7      : ${J2}   (after ${J1D})
  03  All 5 Bands + 11_27      : ${J3}   (after ${J1D})
  04  Drift(L10+16) + P7 + A1  : ${J4}   (after ${J2}, ${J3})
  05  Master Report Bundle     : ${J5}   (after ${J4})

Final outputs will land at:
  results_qwen/summary/qwen_all_reports.md
  results_qwen/summary/qwen_reports.zip
SUMMARY
