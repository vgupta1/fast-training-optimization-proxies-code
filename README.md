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
| `data/` | One PortPy patient (Lung_Patient_2), 40 MB: 6,004 beamlets, 386,584 voxels, no down-sampling. Also `probe_plans.npy`, written by step 1 below |
| `radproxy/objective.py` | The 16 thresholds, the distribution of lambda, and h(x, lambda) in PyTorch |
| `radproxy/lbfgs.py` | Exact solves with L-BFGS (about a minute each on 2 cores); `load_exact`, which reads the saved exact solves (`results/exact_solves.npz`); and the best static plan: the one plan, used for every lambda, with the smallest expected loss |
| `radproxy/proxy.py` | The proxy: embeddings of lambda, k-means centers, softmax weights, mixture of prototypes. The gradient embedding reads the probe plans (step 1); a proxy is built from the saved directions and centers (step 2) |
| `radproxy/training.py` | Projected SGD on the prototypes, with the penalty gamma; the curvature bound L that sets the step size. Builds each proxy from the outputs of steps 2 and 4 |
| `radproxy/provenance.py` | Lists the git commit, computer, number of threads and library versions; every script saves this record next to its results |
| `scripts/make_probe_plans.py` | Step 1 |
| `scripts/make_centers.py`, `scripts/make_static_plan.py` | Step 2 |
| `scripts/solve_exact.py` | Step 3 |
| `scripts/pack_exact.py`, `scripts/summarize_draws.py` | Step 4 |
| `scripts/train.py` | One training run; records validation and test losses along the way. Used by step 5 |
| `scripts/experiment_plugin_vs_learned.py` | Step 5: experiment 1 |
| `scripts/summarize_training.py` | Step 6 |
| `scripts/download_data.py`, `scripts/extract_data.py` | Rebuild `data/` from the raw PortPy files (not needed otherwise) |
| `tests/` | `python -m pytest` (under a minute) |

## Reproducing the radiation experiment

The experiment has six steps. The outputs of steps 1 to 4 are in the repo, so to reproduce the results,
you need only start at step 5. Steps 1 to 4 are optional, and only needed after a change to the data, to
h, or to the distribution of lambda. The last column says which later steps use each step's output.

| Step | Required? | Script | What it computes | Needed by step(s) |
|---|---|---|---|---|
| 1 | optional | `make_probe_plans` | Optimal plans at three values of lambda | 2, 5 |
| 2 | optional | `make_centers`, `make_static_plan` | The centers of every architecture, and the best static plan | 3, 4, 5, 6 |
| 3 | optional | `solve_exact all` | 375 exact solves: test draws and plug-in prototypes | 4 |
| 4 | optional | `pack_exact`, `summarize_draws` | A check of those solves against the saved ones | 5, 6 |
| 5 | **required** | `experiment_plugin_vs_learned` | Experiment 1: plug-in against learned prototypes | 6 |
| 6 | **required** | `summarize_training` | The table of results | |

**Step 1.** The optimal plans at the strictest, middle and loosest lambda. The gradient embedding
describes a lambda by the gradients of h at these three plans.
Writes `data/probe_plans.npy` (in the repo).

**Step 2.** `make_centers`: the principal directions of the gradient embedding; then, for every
architecture (three embeddings, q = 5, 10, 20), the centers that define the softmax weights and the
lambda at which each plug-in prototype is solved. `make_static_plan`: the best static plan, which is
the benchmark that a proxy has to beat.
Writes `results/gradient_directions.npy`, `results/centers/*.npz`, `results/best_static_plan.npy` (in the repo).

**Step 3.** Exact solves at the 200 test draws of lambda and at the 175 lambdas of the plug-in prototypes.
Writes `results/exact/`, one file per solve (not in the repo).

**Step 4.** `pack_exact` stops with an error if one of the 375 solves is missing or was solved at the
wrong lambda, and compares the solves with the saved ones. It changes nothing unless run with `--write`,
which replaces the saved solves. `summarize_draws` prints solve times, how often each threshold binds,
and how far the best static plan is from optimal.
Writes `results/exact_solves.npz` (in the repo), only with `--write`.

**Step 5.** Experiment 1: 18 plug-in runs and 540 training runs with the same centers and softmax
weights, over a grid of sharpness, penalty gamma and step size.
Writes `results/training/`, one file per run (not in the repo).

**Step 6.** Chooses sharpness and step size on the validation draws, then compares the methods on the
test draws. Prints a table.

Every saved solve and training run records the git commit, the computer, the number of threads and the
library versions.

Results on two computers are not identical. Exact solves on a laptop and on CARC (12/27/2026) agreed to
5e-8 of the optimal value, and the plans to 7e-4 of their length; step 4 fails if the optimal values
differ from the saved ones by more than 1e-5 of their size.

### On one computer

From `radiation/`:

    python -m scripts.experiment_plugin_vs_learned --plugin-only   # step 5, only the 18 plug-in runs: a few minutes
    python -m scripts.train gradient_q5 --sharpness 3 --step 16   # step 5, one training run: about 20 minutes
    python -m scripts.summarize_training          # step 6, for the runs so far

The whole of step 5 is 558 runs, about 190 hours on 2 cores. From the repo root, several runs at a time:

    bash run_local.sh plugin_vs_learned           # steps 5 and 6; see the top of the file for options

Steps 1 to 4, if needed:

    python -m scripts.make_probe_plans            # step 1, about 3 minutes
    python -m scripts.make_centers                # step 2, about a minute
    python -m scripts.make_static_plan            # step 2, about a minute
    bash ../run_local.sh exact                    # steps 3 and 4: about 10 hours on 2 cores, less with more
    python -m scripts.pack_exact --write          # step 4, only after a change: replace the saved solves

### On CARC

From the repo root. The batch files use our CARC account; to run them elsewhere, change the `--account`
line. Each `sbatch` command prints a job number; wait until `squeue -u $USER` no longer shows that job
before submitting the next step. Output is in `logs/`.

    bash slurm/setup_env.sh                           # once: Python environment with the versions in requirements.txt; runs the tests
    sbatch slurm/radiation_plugin_vs_learned.sbatch   # step 5: 60 jobs
    sbatch slurm/radiation_summary.sbatch             # step 6, after every job of step 5 has finished

Steps 3 and 4, if needed (steps 1 and 2 take minutes: run them as on one computer, in an interactive job):

    sbatch slurm/radiation_exact.sbatch               # step 3: 20 jobs
    sbatch slurm/radiation_exact_check.sbatch         # step 4, after every job of step 3 has finished

The batch files ask for 4 cores per job and use 2 threads. On CARC an exact solve is about 5 times
slower when the number of threads equals the number of cores given to the job. Seconds for the same
solve on 12/28/2026 (AMD EPYC 7513), from `sbatch slurm/radiation_time_one.sbatch`:

| | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| 4 cores | 40 | 27 | 157 |
| 2 cores | 42 | 127 | 43 |

We did not look for the reason. The solve times saved in `results/exact_solves.npz` are from 12/26/2026
with 4 cores and 4 threads, the slow setting, so they overstate the cost of a solve.

How long to wait, once the jobs have started (time in the queue comes on top):

| Batch file | Jobs | Each job takes | Source |
|---|---|---|---|
| `setup_env.sh` | | a few minutes | |
| `radiation_time_one` | 1 | about 5 minutes | measured 12/28/2026 |
| `radiation_exact` | 20 | about 10 minutes | estimate for 4 cores and 2 threads, from 27 seconds for one solve. Measured at the slow settings (12/26 and 12/28/2026): 35 to 45 minutes |
| `radiation_exact_check` | 1 | about 2 minutes | estimate |
| `radiation_plugin_vs_learned` | 60 | about 3 hours | estimate from 20 minutes per run on 2 cores elsewhere; not yet run on CARC |
| `radiation_summary` | 1 | about 2 minutes | estimate |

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
