#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --array=1-1000
#SBATCH --cpus-per-task=4

export RBOM_STORE=$SLURM_SUBMIT_DIR/.rbom
# 1000 tasks store the environment once; each task adds ~0.5 KiB.
# The store packs itself when loose files exceed $RBOM_AUTOPACK (default 2000).
srun rbom run --label "sweep task $SLURM_ARRAY_TASK_ID" -- python fit.py --seed "$SLURM_ARRAY_TASK_ID"

# Afterwards:  rbom log --job $SLURM_ARRAY_JOB_ID
#              rbom diff <task-on-node-a> <task-on-node-b>   # heterogeneous partitions!
