#!/bin/bash
# Step 5, stage 2 (reporting) of experiment 1: the settings that stage 1 selects for each q and gamma, rerun
# with 10 new training seeds. 180 runs, one per job. Needs every run of stage 1: submit it once every job
# of radiation_plugin_vs_learned.sbatch has finished. If a method has no stable run in stage 1, there are
# fewer than 180 runs and the last jobs do nothing.
# To resubmit after a failure, add --skip-existing to the last line. Then run radiation_summary.sbatch.
# From the repo root:  sbatch slurm/radiation_plugin_vs_learned_seeds.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --job-name=rad-seeds
#SBATCH --time=12:00:00
#SBATCH --array=0-179%100
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
python -u -m scripts.experiment_plugin_vs_learned --stage 2 --task $SLURM_ARRAY_TASK_ID --num-tasks $SLURM_ARRAY_TASK_COUNT
