#!/bin/bash
# One-time setup on CARC, from the repo root:  bash slurm/setup_env.sh
# Makes a Python environment in ~/envs/optproxies with the versions in requirements.txt, then runs the tests.
set -e
source slurm/modules.sh
python3 -m venv $HOME/envs/optproxies
source $HOME/envs/optproxies/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cd radiation
python -m pytest tests
