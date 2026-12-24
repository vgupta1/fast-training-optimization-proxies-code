# Code for the optimization proxies paper

- `radiation/`: radiation therapy with dose thresholds as lambda (PortPy lung data).
- `d_optimal/` (to come): multitask D-optimal design, adapted from Qiran Dong's code,
  https://github.com/Cumberkid/learn-optimization-proxy.
- `slurm/`: batch files for USC CARC.

## Setup

Python 3.11:

    pip install -r requirements.txt        # on an Intel Mac: requirements-mac.txt

## Radiation

Run every command from `radiation/`.

| File | What it does |
|---|---|
| `data/` | One PortPy patient (Lung_Patient_2), 40 MB: 6,004 beamlets, 386,584 voxels, no down-sampling. `probe_plans.npy`: our optimal plans at the strictest, middle and loosest lambda, used by the gradient embedding |
| `radproxy/objective.py` | The 16 thresholds, the distribution of lambda, and h(x, lambda) in PyTorch |
| `radproxy/lbfgs.py` | Exact solves with L-BFGS (30 to 60 seconds each on 2 cores), and the best single plan for every lambda |
| `radproxy/proxy.py` | The proxy: embeddings of lambda, k-means centers, softmax weights, mixture of prototypes |
| `scripts/make_probe_plans.py` | `data/probe_plans.npy`: the optimal plans at the strictest, middle and loosest lambda |
| `scripts/make_centers.py` | PCA for the gradient embedding, then the centers for q = 5, 10, 20: k-means in the embedding, k-means on lambda, and random draws in the embedding (three seeds) |
| `scripts/solve_exact.py` | Exact solves at the 200 test draws of lambda, or for the plug-in prototypes |
| `scripts/summarize_draws.py` | Solve times, how often each threshold binds, how far the best single plan is from optimal |
| `radproxy/training.py` | Projected SGD on the prototypes, with the penalty gamma; the curvature bound L that sets the step size |
| `scripts/train.py` | One training run; records validation and test losses along the way |
| `scripts/train_grid.py` | The first experiment: plug-in against learned prototypes over a grid of sharpness, gamma and step size |
| `scripts/summarize_training.py` | Chooses sharpness and step size on the validation draws, then compares the methods on the test draws |
| `scripts/download_data.py`, `scripts/extract_data.py` | Rebuild `data/` from the raw PortPy files (not needed otherwise) |
| `tests/` | `python -m pytest` (under a minute) |

    python -m scripts.make_probe_plans         # about 3 minutes; its output is in the repo
    python -m scripts.make_centers             # about a minute; its output is in the repo
    python -m scripts.solve_exact test         # 200 solves, 30 to 60 seconds each on 2 cores
    python -m scripts.solve_exact gradient_q5  # likewise for the other files in results/centers
    python -m scripts.summarize_draws

To run the last three steps for every set in one go (about 375 solves, several at a time, resumable):

    bash ../run_local.sh                    # from anywhere; see the top of the file for options

Training (after the exact solves; `results/training/` is not in the repo):

    python -m scripts.train gradient_q5 --sharpness 3 --step 16   # one run, about 20 minutes
    python -m scripts.train_grid --plugin-only                    # the 18 plug-in runs, a few minutes
    python -m scripts.train_grid --list                           # the whole grid: run it on CARC
    python -m scripts.summarize_training

`solve_exact` overwrites saved solves. To finish a job that stopped early, add `--skip-existing`; this is safe only
if h and the distribution of lambda have not changed. After such a change, delete `results/exact/` and rerun every step.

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
    sbatch slurm/radiation_train.sbatch     # the first training experiment (after the plug-in solves)

## License

Code: MIT (see `LICENSE`). Data in `radiation/data/`: CC-BY-NC-4.0, adapted from the PortPy dataset
(see `radiation/data/LICENSE.md`).
