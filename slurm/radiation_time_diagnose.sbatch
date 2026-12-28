#!/bin/bash
# Temporary, 12/28/2026: why is an exact solve about 5 times slower when the number of threads equals
# the number of cores that Slurm gives the job? Measured on AMD EPYC 7513, seconds for the same solve:
#     4 cores: 40 (1 thread), 27 (2 threads), 157 (4 threads)
#     2 cores: 42 (1 thread), 127 (2 threads), 43 (4 threads)
# Guess: idle PyTorch threads keep spinning and take the cores from SciPy's threads, or the reverse.
# This job has 2 cores and always 2 threads, and tries two settings that would stop that.
# From the repo root:  sbatch slurm/radiation_time_diagnose.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=rad-diagnose
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=2
cd radiation
echo "cores given to this job: $(nproc), on $(hostname)"
echo "A. idle PyTorch threads sleep (OMP_WAIT_POLICY=passive):"
OMP_WAIT_POLICY=passive python -u -m scripts.solve_exact test --time-one
echo "B. SciPy's linear algebra on one thread (OPENBLAS_NUM_THREADS=1):"
OPENBLAS_NUM_THREADS=1 python -u -m scripts.solve_exact test --time-one
echo "C. both:"
OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1 python -u -m scripts.solve_exact test --time-one
echo "D. neither (expect about 127 seconds):"
python -u -m scripts.solve_exact test --time-one
