#!/bin/bash
# Time one exact solve with 1, 2 and 4 threads. Saves nothing; the times are in the log.
# On 12/28/2026 (AMD EPYC 7513): 27 seconds with 2 threads, 154 seconds with 4. More threads were much
# slower, so the other batch files ask for 2 cores.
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
OMP_NUM_THREADS=1 python -u -m scripts.solve_exact test --time-one
OMP_NUM_THREADS=2 python -u -m scripts.solve_exact test --time-one
OMP_NUM_THREADS=4 python -u -m scripts.solve_exact test --time-one
