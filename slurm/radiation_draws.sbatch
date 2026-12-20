#!/bin/bash
# Exact solves at the 200 test draws: 20 jobs of 10. To resubmit after a timeout, add --skip-existing
# to the last line.
# From the repo root:  sbatch slurm/radiation_draws.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=rad-draws
#SBATCH --time=8:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
cd radiation
python -u -m scripts.solve_exact test --task $SLURM_ARRAY_TASK_ID --num-tasks 20
