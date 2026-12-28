#!/bin/bash
# Step 6: the table that compares the methods on the test draws. It is in the log.
# From the repo root, once every job of radiation_plugin_vs_learned.sbatch has finished:
#     sbatch slurm/radiation_summary.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=rad-summary
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=2   # with 4 cores: a solve is about 5 times slower when threads equal cores (see the README)
cd radiation
python -u -m scripts.summarize_training
