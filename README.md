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
| `radproxy/training.py` | Projected SGD on the prototypes, with the penalty gamma; the curvature bound L and the mixing constant C that set the unit of the step size, 1 / (C L + gamma). Builds each proxy from the outputs of steps 2 and 4 |
| `radproxy/summary.py` | Groups training runs into methods, chooses tuning parameters on the validation draws, and computes the reported statistics |
| `radproxy/provenance.py` | Lists the git commit, computer, number of threads and library versions; every script saves this record next to its results |
| `scripts/make_probe_plans.py` | Step 1 |
| `scripts/make_centers.py`, `scripts/make_static_plan.py`, `scripts/make_curvature_bound.py` | Step 2 |
| `scripts/solve_exact.py` | Step 3 |
| `scripts/pack_exact.py`, `scripts/summarize_draws.py` | Step 4 |
| `scripts/train.py` | One training run; records validation and test losses along the way. Used by step 5 |
| `scripts/experiment_plugin_vs_learned.py` | Step 5: experiment 1 |
| `scripts/summarize_training.py` | Step 6 |
| `scripts/pack_large_test_set.py`, `scripts/evaluate_tails.py` | Step 7 |
| `scripts/check_longer_training.py` | Not a step of the pipeline: a check from 12/30/2026 of longer training and of starting at the best static plan, at q = 20 (12 runs; `slurm/radiation_check_longer_training.sbatch`) |
| `scripts/download_data.py`, `scripts/extract_data.py` | Rebuild `data/` from the raw PortPy files (not needed otherwise) |
| `tests/` | `python -m pytest` (under a minute) |

## Reproducing the radiation experiment

The experiment has seven steps. The outputs of steps 1 to 4 are in the repo, so to reproduce the results,
you need only start at step 5; step 7 also needs 1,800 more exact solves. Steps 1 to 4 are optional, and only needed after a change to the data, to
h, or to the distribution of lambda. The last column says which later steps use each step's output.

| Step | Required? | Script | What it computes | Needed by step(s) |
|---|---|---|---|---|
| 1 | optional | `make_probe_plans` | Optimal plans at three values of lambda | 2, 5 |
| 2 | optional | `make_centers`, `make_static_plan`, `make_curvature_bound` | The centers of every architecture, the best static plan, and the curvature bound L | 3, 4, 5, 6 |
| 3 | optional | `solve_exact all` | 375 exact solves: test draws and plug-in prototypes | 4 |
| 4 | optional | `pack_exact`, `summarize_draws` | A check of those solves against the saved ones | 5, 6 |
| 5 | **required** | `experiment_plugin_vs_learned` | Experiment 1: plug-in against learned prototypes, in two stages (tuning, then new training seeds) | 6 |
| 6 | **required** | `summarize_training` | The table of results | |
| 7 | **required** | `solve_exact large_test`, `pack_large_test_set`, `evaluate_tails` | The tails: the proxies of experiment 1 on 2,000 test draws | |

**Step 1.** The optimal plans at the strictest, middle and loosest lambda. The gradient embedding
describes a lambda by the gradients of h at these three plans.
Writes `data/probe_plans.npy` (in the repo).

**Step 2.** `make_centers`: the principal directions of the gradient embedding; then, for every
architecture (three embeddings, q = 5, 10, 20), the centers that define the softmax weights and the
lambda at which each plug-in prototype is solved. `make_static_plan`: the best static plan, which is
the benchmark that a proxy has to beat. `make_curvature_bound`: L, a bound on the curvature of h that
holds for every plan and every lambda.
Writes `results/gradient_directions.npy`, `results/centers/*.npz`, `results/best_static_plan.npy`,
`results/curvature_bound.npy` (in the repo).

**Step 3.** Exact solves at the 200 test draws of lambda and at the 175 lambdas of the plug-in prototypes.
Writes `results/exact/`, one file per solve (not in the repo).

**Step 4.** `pack_exact` stops with an error if one of the 375 solves is missing or was solved at the
wrong lambda, and compares the solves with the saved ones. It changes nothing unless run with `--write`,
which replaces the saved solves. `summarize_draws` prints solve times, how often each threshold binds,
and how far the best static plan is from optimal.
Writes `results/exact_solves.npz` (in the repo), only with `--write`.

**Step 5.** Experiment 1: plug-in against learned prototypes with the same centers and softmax weights
(k-means in the gradient embedding, q = 5, 10, 20). The learned prototypes start at the best static plan,
and the penalty pulls them toward it. Stage 1, tuning: 18 plug-in runs and 288 training runs over a grid
of sharpness, penalty gamma (0, 0.01, 0.1, 1) and step size, one training seed each. Stage 2, reporting:
for each q and gamma, the sharpness and step size with the lowest loss on the validation draws, rerun with
10 new training seeds (120 runs). Stage 2 needs every run of stage 1.
Writes `results/training/`, one file per run (not in the repo).

The first version of this experiment (12/30/2026, commit `2640a96`, 558 runs) started the prototypes at
zero with the penalty toward zero. Its runs had not converged after 5,000 steps, and at q = 20 they were
worse than plug-in; `scripts/check_longer_training.py` shows that a start at the static plan fixes this.
Its files (`..._zero_..._zero_T5000_...`) can stay in `results/training/`: the summary reads only the runs
of the current experiment.

The step size is a multiple (0.5, 1, 2, 4) of 1 / (C L + gamma), the step of our theorems: L bounds
the curvature of h, and C, the largest eigenvalue of E[phi phi^T], accounts for the mixing weights. The
bound is a worst case, so we tune the multiple and allow values above 1; 8 was unstable in nearly every
run of the first version. A run whose validation objective
rises above 4 times its lowest value so far is stopped and marked as diverged; this only saves time, since
such a run would not be selected.

**Step 6.** Chooses sharpness and step size on the validation draws of stage 1, then compares the methods
on the test draws: for learned prototypes, the average and the standard deviation over the 10 seeds of
stage 2, and the difference from plug-in paired draw by draw. Every statistic of a learned row, the median
and the worst suboptimality included, is computed for each seed and then averaged over the seeds. Seeds
that diverged are included, so they show up as a large standard deviation, and their number is reported. Also reports the rows with gamma chosen on
the validation draws, whether a chosen value is at the end of its grid, and whether the validation loss
was still falling at the end of training. Stops if a run is missing.
Prints a table and writes `results/plugin_vs_learned_stage2.csv`.

**Step 7.** The tails of the suboptimality. With 200 test draws, the worst 5% is 10 draws, so this step
evaluates the final prototypes of experiment 1 on a large test set: the 200 test draws and 1,800 more from
the same seed. It needs the optimal value at each new draw (`solve_exact large_test`, 1,800 solves, about
a minute each; `pack_large_test_set` gathers them) but no training. Plug-in and learned prototypes choose
different sharpness values on the validation draws, so each is also evaluated at the other's sharpness,
which separates the effect of blending the prototypes from the effect of learning them. Reports the 90th,
95th and 99th percentiles of the suboptimality, the mean of the worst 5% of the draws, and the worst draw.
Writes `results/exact/large_test/` (not in the repo), `results/large_test_values.npz`, `results/tails.csv`
and `results/tails.npz`, the loss of every proxy at every draw.

Every saved solve and training run records the git commit, the computer, the number of threads and the
library versions.

Results on two computers are not identical. Exact solves on a laptop and on CARC (12/27/2026) agreed to
5e-8 of the optimal value, and the plans to 7e-4 of their length; step 4 fails if the optimal values
differ from the saved ones by more than 1e-5 of their size.

### On one computer

From `radiation/`:

    python -m scripts.experiment_plugin_vs_learned --plugin-only   # step 5, only the 18 plug-in runs: a few minutes
    python -m scripts.train gradient_q5 --sharpness 3 --step 4    # step 5, one training run: about 15 minutes
    python -m scripts.summarize_training --stage 1 --partial      # step 6, for the runs of stage 1 so far
    python -m scripts.solve_exact large_test --task 0 --num-tasks 4 --skip-existing   # step 7: 1,800 solves, about 30 hours
                                                                  #   on one core; here task 0 of 4, to run side by side
    python -m scripts.pack_large_test_set                             # step 7, once every solve is there
    python -m scripts.evaluate_tails                              # step 7: about 10 minutes

The whole of step 5 is 306 + 120 runs, about 105 hours on 2 cores. From the repo root, several runs at a time:

    bash run_local.sh plugin_vs_learned           # steps 5 and 6; see the top of the file for options

Steps 1 to 4, if needed:

    python -m scripts.make_probe_plans            # step 1, about 3 minutes
    python -m scripts.make_centers                # step 2, about a minute
    python -m scripts.make_static_plan            # step 2, about a minute
    python -m scripts.make_curvature_bound        # step 2, a few seconds
    bash ../run_local.sh exact                    # steps 3 and 4: about 10 hours on 2 cores, less with more
    python -m scripts.pack_exact --write          # step 4, only after a change: replace the saved solves

### On CARC

From the repo root. The batch files use our CARC account; to run them elsewhere, change the `--account`
line. Each `sbatch` command prints a job number; wait until `squeue -u $USER` no longer shows that job
before submitting the next step. Output is in `logs/`.

    bash slurm/setup_env.sh                           # once: Python environment with the versions in requirements.txt; runs the tests
    sbatch slurm/radiation_plugin_vs_learned.sbatch         # step 5, stage 1: 306 jobs, one run each
    sbatch slurm/radiation_plugin_vs_learned_seeds.sbatch   # step 5, stage 2: 120 jobs, after every job of stage 1 has finished
    sbatch slurm/radiation_summary.sbatch                   # step 6, after every job of stage 2 has finished
    sbatch slurm/radiation_exact_large_test.sbatch          # step 7: 100 jobs of 18 exact solves each
    sbatch slurm/radiation_tails.sbatch                     # step 7, after every job of the line above has finished

Steps 3 and 4, if needed (steps 1 and 2 take minutes: run them as on one computer, in an interactive job):

    sbatch slurm/radiation_exact.sbatch               # step 3: 20 jobs
    sbatch slurm/radiation_exact_check.sbatch         # step 4, after every job of step 3 has finished

Every batch file asks for 1 core and uses 1 thread, and the array jobs run one training run per job, at
most 100 at a time (`%100` in the `--array` line). CARC bills for what a job reserves (1 unit per core
and per 4 GB, per minute). On 12/30/2026 its `normal` service class, the one our account uses, allowed
each user 100 running jobs, 5,000 submitted jobs and 2,000 cores (`sacctmgr show qos`, columns MaxJobsPU,
MaxSubmitPU, MaxTRESPU; `sacctmgr show assoc user=$USER format=account,partition,qos`); its Running Jobs
page still said 500 running jobs. Arrays can have up to 5,001 jobs (`scontrol show config | grep
MaxArraySize`); our largest has 306.

We chose 1 thread after timing one exact solve with threads set by hand: with several threads the time
was erratic. Seconds for the same solve on 12/28/2026 (AMD EPYC 7513). With 1 core and 1 thread, the
setting of the batch files, it took 58 seconds on 12/30/2026, while about 100 of our training jobs were
running (`sbatch slurm/radiation_time_one.sbatch`):

| | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| 4 cores | 40 | 27 | 157 |
| 2 cores | 42 | 127 | 43 |

We did not look for the reason for the slow cases. The solve times saved in `results/exact_solves.npz`
are from 12/26/2026 with 4 cores and 4 threads, a slow setting, so they overstate the cost of a solve.

How long to wait, once the jobs have started (time in the queue comes on top):

| Batch file | Jobs | Each job takes | Source |
|---|---|---|---|
| `setup_env.sh` | | a few minutes | |
| `radiation_time_one` | 1 | about 5 minutes | measured 12/28/2026 |
| `radiation_exact` | 20 | about 20 minutes | estimate from 58 seconds for one solve with 1 core and 1 thread. Measured at the slow settings (12/26 and 12/28/2026): 35 to 45 minutes |
| `radiation_exact_check` | 1 | about 2 minutes | estimate |
| `radiation_plugin_vs_learned` | 306, 100 at a time | 20 to 40 minutes | runs of the first version on 12/30/2026 (from zero). Time limit 12 hours |
| `radiation_plugin_vs_learned_seeds` | 120, 100 at a time | 20 to 40 minutes | not yet run; same estimate |
| `radiation_summary` | 1 | about 2 minutes | estimate |
| `radiation_exact_large_test` | 100 | about 20 minutes | estimate from 58 seconds for one solve |
| `radiation_tails` | 1 | about 15 minutes | estimate |

If a job fails or stops at its time limit, add `--skip-existing` to the last line of its batch file and
submit it again; finished solves and runs are kept. This is safe only if the code and the distribution of lambda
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
