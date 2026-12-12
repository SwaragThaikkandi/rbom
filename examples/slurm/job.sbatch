#!/bin/bash
#SBATCH --job-name=sim
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00

module load gcc/13.2.0 openblas/0.3.26
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Store lives next to your project; every job appends to it.
export RBOM_STORE=$SLURM_SUBMIT_DIR/.rbom

# Option A: record once, then run as usual (<100 ms once caches are warm).
rbom record --label "baseline sweep" --input params.yaml

# Option B: wrap the step to also capture exit status, peak memory, the
# shared libraries actually loaded (BLAS, libm, CUDA ...) and output hashes.
# The probe checks how gcc with *your* flags treats floating point.
srun rbom run --label "baseline sweep" \
     --probe-cc "gcc -O3 -march=native" \
     --output results/ \
     -- ./simulate --config params.yaml
