#!/bin/bash
# Step 3, optional: the 375 exact solves (200 test draws, 175 plug-in prototypes) in 20 jobs, about 20
# solves each. Writes radiation/results/exact/. To resubmit after a timeout, add --skip-existing to the
# last line. Then run radiation_exact_check.sbatch.
# From the repo root:  sbatch slurm/radiation_exact.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=rad-exact
#SBATCH --time=1:30:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=2   # with 4 cores: a solve is about 5 times slower when threads equal cores (see the README)
cd radiation
python -u -m scripts.solve_exact all --task $SLURM_ARRAY_TASK_ID --num-tasks $SLURM_ARRAY_TASK_COUNT
