#!/usr/bin/env bash
#SBATCH --job-name=qwen_01d_agg
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=logs/qwen_01d_agg_%j.out
#SBATCH --error=logs/qwen_01d_agg_%j.err

source slurm/qwen/_env.sh

python scripts/06_phase1b_diagnostics.py \
    --mode a8_aggregate \
    --out_dir "${RES_ROOT}/a8" \
    --seeds "42,43,44"

python scripts/05_analyze_representations.py \
    --mode aggregate_seeds \
    --out_dir "${RES_ROOT}/rep" \
    --seeds "42,43,44" \
    --peak_layer 10
