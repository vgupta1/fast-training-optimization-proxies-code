#!/bin/bash
# Time a single solve.
# From the repo root:  sbatch slurm/radiation_one.sbatch
#SBATCH --account=guptavis_416
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=rad-one
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

set -e
source slurm/modules.sh
source $HOME/envs/optproxies/bin/activate
cd radiation
python -u -m scripts.solve_exact test --only 0
