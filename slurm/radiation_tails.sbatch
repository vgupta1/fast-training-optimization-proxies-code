#!/bin/bash
# Step 7, part 2: gather the optimal values of the large test set, then evaluate the final prototypes of
# experiment 1 on it. The table is in the log and in radiation/results/tails.csv.
# From the repo root, once every job of radiation_exact_large_test.sbatch has finished (and with the runs
# of experiment 1 in radiation/results/training/):
#     sbatch slurm/radiation_tails.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --job-name=rad-tails
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
python -u -m scripts.pack_large_test_set
python -u -m scripts.evaluate_tails
