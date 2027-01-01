#!/bin/bash
# Step 7, part 1: exact solves at the 1,800 draws that the large test set adds to the test draws, in 100
# jobs of 18 solves each. Writes radiation/results/exact/large_test/. To resubmit after a failure, add
# --skip-existing to the last line. Then run radiation_tails.sbatch.
# From the repo root:  sbatch slurm/radiation_exact_large_test.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --job-name=rad-exact-large
#SBATCH --time=1:30:00
#SBATCH --array=0-99
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
python -u -m scripts.solve_exact large_test --task $SLURM_ARRAY_TASK_ID --num-tasks $SLURM_ARRAY_TASK_COUNT
