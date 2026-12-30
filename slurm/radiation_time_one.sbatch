#!/bin/bash
# Time one exact solve with the setting of the other batch files: 1 core, 1 thread. Saves nothing; the
# time is in the log. To try another number of cores (threads = cores):
#     sbatch --cpus-per-task=2 slurm/radiation_time_one.sbatch
# Measured on 12/28/2026 (AMD EPYC 7513), seconds for the same solve, with threads set by hand:
#     4 cores: 40 (1 thread), 27 (2 threads), 157 (4 threads)
#     2 cores: 42 (1 thread), 127 (2 threads), 43 (4 threads)
# We did not look for the reason for the slow cases. 1 core with 1 thread: 58 on 12/30/2026, while about
# 100 of our training jobs were running.
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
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
python -u -m scripts.solve_exact test --time-one
