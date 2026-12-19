# Code for the optimization proxies paper

- `radiation/`: radiation therapy with dose thresholds as lambda (PortPy lung data).
- `d_optimal/` (to come): multitask D-optimal design, adapted from Qiran Dong's code,
  https://github.com/Cumberkid/learn-optimization-proxy.
- `slurm/`: batch files for USC CARC.

## Setup

Python 3.11:

    pip install -r requirements.txt

The exact solves use Gurobi, which needs a license; `--solver CLARABEL` is a free, slower alternative.

## Radiation

Run every command from `radiation/`.

| File | What it does |
|---|---|
| `data/` | One PortPy patient (Lung_Patient_2), 40 MB: 6,004 beamlets, 386,584 voxels, no down-sampling |
| `radproxy/objective.py` | The 16 thresholds, the distribution of lambda, and h(x, lambda) in PyTorch |
| `radproxy/exact_solver.py` | The same problem in CVXPY, for exact solves |
| `scripts/solve_draws.py` | Exact solves at the 200 test draws of lambda |
| `scripts/summarize_draws.py` | Solve times, how often each threshold binds, how well one fixed plan does |
| `scripts/download_data.py`, `scripts/extract_data.py` | Rebuild `data/` from the raw PortPy files (not needed otherwise) |
| `tests/` | `python -m pytest` (about 10 seconds) |

    python -m scripts.solve_draws          # about 10 minutes per draw with CLARABEL on 2 cores; use Slurm for all 200
    python -m scripts.summarize_draws

To rebuild `data/` from the raw files (Python 3.12, separate environment; 3.2 GB download):

    pip install -r ../requirements-extract.txt
    python -m scripts.download_data
    python -m scripts.extract_data --data-dir portpy_data/data

The ridge constant `RIDGE = 1e-6` in `objective.py` is a placeholder.

## CARC

Run from the repo root. The batch files use our CARC account; to run them elsewhere, change the `--account` line.

    bash slurm/setup_env.sh                 # once
    sbatch slurm/radiation_one.sbatch       # time one solve
    sbatch slurm/radiation_draws.sbatch     # all 200 draws

## License

Code: MIT (see `LICENSE`). Data in `radiation/data/`: CC-BY-NC-4.0, adapted from the PortPy dataset
(see `radiation/data/LICENSE.md`).
