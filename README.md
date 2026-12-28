# Code for the optimization proxies paper

- `radiation/`: radiation therapy with dose thresholds as lambda (PortPy lung data).
- `d_optimal/` (to come): multitask D-optimal design, adapted from Qiran Dong's code,
  https://github.com/Cumberkid/learn-optimization-proxy.
- `slurm/`: batch files for USC CARC.
- `run_local.sh`: the same steps on one computer.

## Setup

Python 3.11:

    pip install -r requirements.txt        # on an Intel Mac: requirements-mac.txt

## Radiation

Run the Python commands from `radiation/`. The files:

| File | What it does |
|---|---|
| `data/` | One PortPy patient (Lung_Patient_2), 40 MB: 6,004 beamlets, 386,584 voxels, no down-sampling. `probe_plans.npy`: our optimal plans at the strictest, middle and loosest lambda, used by the gradient embedding |
| `radproxy/objective.py` | The 16 thresholds, the distribution of lambda, and h(x, lambda) in PyTorch |
| `radproxy/lbfgs.py` | Exact solves with L-BFGS (one to three minutes each), and the best single plan for every lambda |
| `radproxy/proxy.py` | The proxy: embeddings of lambda, k-means centers, softmax weights, mixture of prototypes |
| `scripts/make_probe_plans.py` | `data/probe_plans.npy`: the optimal plans at the strictest, middle and loosest lambda |
| `scripts/make_centers.py` | PCA for the gradient embedding, then the centers for q = 5, 10, 20: k-means in the embedding, k-means on lambda, and random draws in the embedding (three seeds) |
| `scripts/make_single_plan.py` | `results/best_single_plan.npy`: the best single plan for every lambda |
| `scripts/solve_exact.py` | Exact solves at the 200 test draws of lambda, and for the plug-in prototypes; one file per solve |
| `scripts/pack_exact.py` | Checks those solves and compares them with `results/exact_solves.npz`; with `--write`, replaces it |
| `radproxy/saved.py` | Reads `results/exact_solves.npz`; the record of where each result was computed |
| `scripts/summarize_draws.py` | Solve times, how often each threshold binds, how far the best single plan is from optimal |
| `radproxy/training.py` | Projected SGD on the prototypes, with the penalty gamma; the curvature bound L that sets the step size |
| `scripts/train.py` | One training run; records validation and test losses along the way |
| `scripts/train_grid.py` | The first experiment: plug-in against learned prototypes over a grid of sharpness, gamma and step size |
| `scripts/summarize_training.py` | Chooses sharpness and step size on the validation draws, then compares the methods on the test draws |
| `scripts/download_data.py`, `scripts/extract_data.py` | Rebuild `data/` from the raw PortPy files (not needed otherwise) |
| `tests/` | `python -m pytest` (under a minute) |

## Reproducing the radiation experiment

The experiment has six steps. The outputs of steps 1 to 4 are in the repo, so to reproduce the results
start at step 5. Steps 1 to 4 are needed only after a change to the data, to h, or to the distribution
of lambda; then rerun them in order. The last column says which later steps use each output.

| Step | Optional? | Script | What it computes | Writes | Needed by step(s) |
|---|---|---|---|---|---|
| 1 | yes, output in the repo | `make_probe_plans` | The optimal plans at three values of lambda (strictest, middle, loosest); the gradient embedding measures gradients of h at these plans | `data/probe_plans.npy` | 2, 5 |
| 2 | yes, output in the repo | `make_centers`, `make_single_plan` | The directions of the gradient embedding, the centers that define the softmax weights for every architecture (q = 5, 10, 20), and the lambda at which each plug-in prototype is solved; the best single plan for every lambda, which is the benchmark | `results/gradient_directions.npy`, `results/centers/*.npz`, `results/best_single_plan.npy` | 3, 4, 5, 6 |
| 3 | yes | `solve_exact all` | 375 exact solves: the 200 test draws of lambda, and the 175 plug-in prototypes | `results/exact/`, one file per solve (not in the repo) | 4 |
| 4 | yes, output in the repo | `pack_exact`, `summarize_draws` | Checks that all 375 solves are there and compares them with the saved ones; with `--write`, replaces the saved ones. Then solve times, how often each threshold binds, and how far the best single plan is from optimal | `results/exact_solves.npz` (only with `--write`) | 5, 6 |
| 5 | **no** | `train_grid` | The experiment: 18 plug-in and 540 training runs over a grid of sharpness, gamma and step size | `results/training/` (not in the repo) | 6 |
| 6 | **no** | `summarize_training` | Chooses sharpness and step size on the validation draws, then compares the methods on the test draws | a table, printed | |

Every saved solve and training run records the git commit, the computer, the number of threads and the
library versions.

Results on two computers are not identical. Exact solves on a laptop and on CARC (12/27/2026) agreed to
5e-8 of the optimal value, and the plans to 7e-4 of their length; step 4 fails if the optimal values
differ from the saved ones by more than 1e-5 of their size.

### On one computer

From `radiation/`:

    python -m scripts.train_grid --plugin-only    # step 5, only the 18 plug-in runs: a few minutes
    python -m scripts.train gradient_q5 --sharpness 3 --step 16   # step 5, one training run: about 20 minutes
    python -m scripts.summarize_training          # step 6, for the runs so far

The whole of step 5 is 558 runs, about 190 hours on 2 cores. From the repo root, several runs at a time:

    bash run_local.sh train                       # steps 5 and 6; see the top of the file for options

Steps 1 to 4, if needed:

    python -m scripts.make_probe_plans            # step 1, about 3 minutes
    python -m scripts.make_centers                # step 2, about a minute
    python -m scripts.make_single_plan            # step 2, about a minute
    bash ../run_local.sh exact                    # steps 3 and 4: about 10 hours on 2 cores, less with more
    python -m scripts.pack_exact --write          # step 4, only after a change: replace the saved solves

### On CARC

From the repo root. The batch files use our CARC account; to run them elsewhere, change the `--account`
line. Each `sbatch` command prints a job number; wait until `squeue -u $USER` no longer shows that job
before submitting the next step. Output is in `logs/`.

    bash slurm/setup_env.sh                       # once: Python environment with the versions in requirements.txt; runs the tests
    sbatch slurm/radiation_train.sbatch           # step 5: 60 jobs
    sbatch slurm/radiation_summary.sbatch         # step 6, after every job of step 5 has finished

Steps 3 and 4, if needed (steps 1 and 2 take minutes: run them as on one computer, in an interactive job):

    sbatch slurm/radiation_exact.sbatch           # step 3: 20 jobs
    sbatch slurm/radiation_exact_check.sbatch     # step 4, after every job of step 3 has finished

To time one exact solve with 2 and with 4 threads: `sbatch slurm/radiation_time_one.sbatch`.

If a job stops at its time limit, add `--skip-existing` to the last line of its batch file and submit it
again; finished solves and runs are kept. This is safe only if the code and the distribution of lambda
have not changed.

### Rebuilding the data

To rebuild `data/` from the raw PortPy files (Python 3.12, separate environment; 3.2 GB download), from
`radiation/`:

    pip install -r ../requirements-extract.txt
    python -m scripts.download_data
    python -m scripts.extract_data --data-dir portpy_data/data

## License

Code: MIT (see `LICENSE`). Data in `radiation/data/`: CC-BY-NC-4.0, adapted from the PortPy dataset
(see `radiation/data/LICENSE.md`).
