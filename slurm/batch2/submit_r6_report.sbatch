#!/usr/bin/env bash
#SBATCH --job-name=b2_r6_rep
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/b2_r6_rep_%j.out
#SBATCH --error=logs/b2_r6_rep_%j.err

source slurm/batch1/_env.sh
python scripts/11_r6_report.py
