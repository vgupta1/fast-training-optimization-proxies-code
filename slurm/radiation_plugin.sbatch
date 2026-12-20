#!/bin/bash
# Exact solves for all 105 plug-in prototypes, 20 jobs. To resubmit after a timeout, add
# --skip-existing to the solve_exact line.
# From the repo root:  sbatch slurm/radiation_plugin.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=rad-plugin
#SBATCH --time=8:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
cd radiation
for f in results/centers/*.npz; do
    python -u -m scripts.solve_exact $(basename $f .npz) --task $SLURM_ARRAY_TASK_ID --num-tasks 20
done
