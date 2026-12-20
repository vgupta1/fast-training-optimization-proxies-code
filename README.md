# Code for the optimization proxies paper

- `radiation/`: radiation therapy with dose thresholds as lambda (PortPy lung data).
- `d_optimal/` (to come): multitask D-optimal design, adapted from Qiran Dong's code,
  https://github.com/Cumberkid/learn-optimization-proxy.
- `slurm/`: batch files for USC CARC.

## Setup

Python 3.11:

    pip install -r requirements.txt        # on an Intel Mac: requirements-mac.txt

The exact solves use Gurobi, which needs a license; `--solver CLARABEL` is a free, slower alternative.

## Radiation

Run every command from `radiation/`.

| File | What it does |
|---|---|
| `data/` | One PortPy patient (Lung_Patient_2), 40 MB: 6,004 beamlets, 386,584 voxels, no down-sampling. `probe_plans.npy`: our optimal plans at the strictest, middle and loosest lambda, used by the gradient embedding |
| `radproxy/objective.py` | The 16 thresholds, the distribution of lambda, and h(x, lambda) in PyTorch |
| `radproxy/exact_solver.py` | The same problem in CVXPY, for exact solves |
| `radproxy/lbfgs.py` | Fast exact solves (about 30 seconds), and the best single plan for every lambda |
| `radproxy/proxy.py` | The proxy: embeddings of lambda, k-means centers, softmax weights, mixture of prototypes |
| `scripts/make_centers.py` | PCA for the gradient embedding, then the centers (k-means in the embedding, k-means on lambda, equispaced) for q = 5, 10, 20 |
| `scripts/solve_exact.py` | Exact solves at the 200 test draws of lambda, or for the plug-in prototypes |
| `scripts/compare_ranges.py` | How far the best single plan is from optimal, for different threshold ranges |
| `scripts/summarize_draws.py` | Solve times, how often each threshold binds, how well one fixed plan does |
| `scripts/download_data.py`, `scripts/extract_data.py` | Rebuild `data/` from the raw PortPy files (not needed otherwise) |
| `tests/` | `python -m pytest` (under a minute) |

    python -m scripts.make_centers             # about a minute; its output is in the repo
    python -m scripts.solve_exact test         # about 10 minutes per solve with CLARABEL on 2 cores; use Slurm
    python -m scripts.solve_exact gradient_q5  # likewise for the other files in results/centers
    python -m scripts.summarize_draws

`solve_exact` overwrites saved solves. To finish a job that stopped early, add `--skip-existing`; this is safe only
if h and the distribution of lambda have not changed.

To rebuild `data/` from the raw files (Python 3.12, separate environment; 3.2 GB download):

    pip install -r ../requirements-extract.txt
    python -m scripts.download_data
    python -m scripts.extract_data --data-dir portpy_data/data

## CARC

Run from the repo root. The batch files use our CARC account; to run them elsewhere, change the `--account` line.

    bash slurm/setup_env.sh                 # once
    sbatch slurm/radiation_one.sbatch       # time one solve
    sbatch slurm/radiation_draws.sbatch     # all 200 test draws
    sbatch slurm/radiation_plugin.sbatch    # all plug-in prototypes

## License

Code: MIT (see `LICENSE`). Data in `radiation/data/`: CC-BY-NC-4.0, adapted from the PortPy dataset
(see `radiation/data/LICENSE.md`).
