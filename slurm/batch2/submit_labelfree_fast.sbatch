#!/usr/bin/env bash
#SBATCH --job-name=b2_lf2
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --array=0-1
#SBATCH --output=logs/b2_lf2_%A_%a.out
#SBATCH --error=logs/b2_lf2_%A_%a.err

set -euo pipefail
source slurm/batch1/_env.sh

if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
    python -u scripts/11g_labelfree_gradnorm.py --family llama
else
    python -u scripts/11g_labelfree_gradnorm.py --family qwen
fi
