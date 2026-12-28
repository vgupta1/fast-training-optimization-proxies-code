#!/bin/bash
# Step 5: the first training experiment (scripts/train_grid.py), 558 runs in 60 jobs, about 20 minutes
# per run. Writes radiation/results/training/. To resubmit after a timeout, add --skip-existing to the
# last line. Then run radiation_summary.sbatch.
# From the repo root:  sbatch slurm/radiation_train.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=rad-train
#SBATCH --time=8:00:00
#SBATCH --array=0-59
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
python -u -m scripts.train_grid --task $SLURM_ARRAY_TASK_ID --num-tasks $SLURM_ARRAY_TASK_COUNT
