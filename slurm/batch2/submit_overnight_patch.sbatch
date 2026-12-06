#!/usr/bin/env bash
#SBATCH --job-name=b2_patch
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --array=0-1
#SBATCH --output=logs/b2_patch_%A_%a.out
#SBATCH --error=logs/b2_patch_%A_%a.err

set -euo pipefail
source slurm/batch1/_env.sh

if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
    echo "[$(date -u +%H:%M:%S)] [SHARD 0] Label-free narrow-task gradient norms"
    python -u scripts/11g_labelfree_gradnorm.py
else
    echo "[$(date -u +%H:%M:%S)] [SHARD 1] Llama L2(2.0) 994-prompt A1 + parse_v3 (seeds 42-45)"
    python -u scripts/11h_eval_l2_a1_only.py
fi
