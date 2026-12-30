#!/bin/bash
# Step 5, stage 1 (tuning) of experiment 1, plug-in against learned prototypes
# (scripts/experiment_plugin_vs_learned.py): 558 runs, one per job, at most 100 jobs at a time (CARC's limit
# on running jobs per user). A training run takes about 15 minutes on 2 cores elsewhere; not yet timed here.
# Writes radiation/results/training/. To resubmit after a failure, add --skip-existing to the last line.
# Then run radiation_plugin_vs_learned_seeds.sbatch.
# From the repo root:  sbatch slurm/radiation_plugin_vs_learned.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --job-name=rad-train
#SBATCH --time=2:00:00
#SBATCH --array=0-557%100
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
python -u -m scripts.experiment_plugin_vs_learned --stage 1 --task $SLURM_ARRAY_TASK_ID --num-tasks $SLURM_ARRAY_TASK_COUNT
