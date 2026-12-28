#!/bin/bash
# Time one exact solve with 1, 2 and 4 threads. Saves nothing; the times are in the log.
# To see how the time depends on the cores that Slurm gives the job, also run it with 2 cores:
#     sbatch --cpus-per-task=2 slurm/radiation_time_one.sbatch
# Measured on 12/28/2026 (AMD EPYC 7513), seconds for the same solve:
#     4 cores: 40 (1 thread), 27 (2 threads), 157 (4 threads)
#     2 cores: 42 (1 thread), 127 (2 threads), 43 (4 threads)
# So a solve is about 5 times slower when threads equal cores. We did not look for the reason; the
# other batch files ask for 4 cores and use 2 threads.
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
