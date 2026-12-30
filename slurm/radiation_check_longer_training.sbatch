#!/bin/bash
# A check before rerunning experiment 1 (scripts/check_longer_training.py): at q = 20, longer training from
# zero, and training from the best static plan with the penalty pulling toward it. 12 runs, one per job.
# The 20,000-step runs should take about 4 times as long as a run of experiment 1 (20 to 40 minutes on
# 12/30/2026). Writes radiation/results/training/.
# From the repo root:  sbatch slurm/radiation_check_longer_training.sbatch
# Then, in an interactive job, from radiation/:  python -m scripts.check_longer_training --table
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --job-name=rad-check-longer
#SBATCH --time=12:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
python -u -m scripts.check_longer_training --task $SLURM_ARRAY_TASK_ID --num-tasks $SLURM_ARRAY_TASK_COUNT
