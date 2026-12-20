#!/bin/bash
# One-time setup on CARC, from the repo root:  bash slurm/setup_env.sh
set -e
source slurm/modules.sh
python3 -m venv $HOME/envs/optproxies
source $HOME/envs/optproxies/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import cvxpy, gurobipy, torch; print('torch', torch.__version__, 'cvxpy', cvxpy.__version__, 'gurobi', gurobipy.gurobi.version(), cvxpy.installed_solvers())"
