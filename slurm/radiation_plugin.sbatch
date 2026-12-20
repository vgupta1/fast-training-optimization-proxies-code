#!/bin/bash
# Exact solves for all 175 plug-in prototypes, 20 jobs. To resubmit after a timeout, add
# --skip-existing to the solve_exact line.
# From the repo root:  sbatch slurm/radiation_plugin.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=rad-plugin
#SBATCH --time=1:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x-%A_%a.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd radiation
for f in results/centers/*.npz; do
    python -u -m scripts.solve_exact $(basename $f .npz) --task $SLURM_ARRAY_TASK_ID --num-tasks 20
done
