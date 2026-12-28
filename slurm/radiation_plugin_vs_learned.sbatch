#!/bin/bash
# Step 5: experiment 1, plug-in against learned prototypes (scripts/experiment_plugin_vs_learned.py):
# 558 runs in 60 jobs, about 20 minutes
# per run. Writes radiation/results/training/. To resubmit after a timeout, add --skip-existing to the
# last line. Then run radiation_summary.sbatch.
# From the repo root:  sbatch slurm/radiation_plugin_vs_learned.sbatch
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
export OMP_NUM_THREADS=2   # with 4 cores: a solve is about 5 times slower when threads equal cores (see the README)
cd radiation
python -u -m scripts.experiment_plugin_vs_learned --task $SLURM_ARRAY_TASK_ID --num-tasks $SLURM_ARRAY_TASK_COUNT
