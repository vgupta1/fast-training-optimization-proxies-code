#!/bin/bash
# Plug-in prototypes: exact solves at all 105 anchors, 20 jobs. Safe to resubmit.
# From the repo root:  sbatch slurm/radiation_anchors.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=rad-anchors
#SBATCH --time=8:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
cd radiation
for f in results/anchors/*.npy; do
    python -u -m scripts.solve_exact $(basename $f .npy) --task $SLURM_ARRAY_TASK_ID --num-tasks 20
done
