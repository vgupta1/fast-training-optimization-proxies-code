#!/bin/bash
# Time one exact solve with 1, 2 and 4 threads. Saves nothing; the times are in the log.
# To see how the time depends on the cores that Slurm gives the job, also run it with 2 cores:
#     sbatch --cpus-per-task=2 slurm/radiation_time_one.sbatch
# Measured on 12/28/2026 (AMD EPYC 7513), same solve: 4 cores and 2 threads, 27 seconds; 4 cores and
# 4 threads, 154 seconds; in the array jobs, 2 cores and 2 threads, about 90 seconds.
# From the repo root:  sbatch slurm/radiation_time_one.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=rad-time
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
echo "cores given to this job: $(nproc)"
lscpu | grep -E "Model name|Thread|Core|Socket"
OMP_NUM_THREADS=1 python -u -m scripts.solve_exact test --time-one
OMP_NUM_THREADS=2 python -u -m scripts.solve_exact test --time-one
OMP_NUM_THREADS=4 python -u -m scripts.solve_exact test --time-one
