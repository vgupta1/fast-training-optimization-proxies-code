#!/bin/bash
# Step 6: the table that compares the methods on the test draws. It is in the log and in
# radiation/results/plugin_vs_learned_stage2.csv.
# From the repo root, once every job of radiation_plugin_vs_learned_seeds.sbatch has finished:
#     sbatch slurm/radiation_summary.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --job-name=rad-summary
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
python -u -m scripts.summarize_training
