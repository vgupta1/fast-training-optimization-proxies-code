"""Choosing tuning parameters on the validation draws, and comparing methods on the test draws.

A run is a dictionary: its settings (SETTINGS) and what scripts.train saved. A method is a set of runs that
agree on every setting except the tuned ones (for example sharpness and step) and the training seed (run).
Tuning uses the runs with run = 0 and reads only their validation losses. The runs with other seeds are
only for reporting.
"""
from collections import defaultdict

import numpy as np
import torch

from .lbfgs import load_exact
from .objective import TEST_SEED, TEST_SIZE, draw_lambdas
from .training import DEFAULTS, run_path

SETTINGS = ("centers", "sharpness", *DEFAULTS)   # every setting of a run, the training seed (run) included


def load_runs(configs, partial=False):
    """The saved runs of a list of configurations, without their prototypes. Stops with an error if a run
    is missing, unless partial, which skips the missing ones."""
    runs = []
    for config in configs:
        try:
            with np.load(run_path(config)) as z:
                runs.append({k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files if k != "B"})
        except FileNotFoundError:
            if not partial:
                raise
    return runs


def static_plan_losses(obj, lam):
    """The losses of the best static plan at each row of lam."""
    static = torch.from_numpy(np.load("results/best_static_plan.npy"))[:, None]
    with torch.no_grad():
        return torch.cat([obj.loss(static.expand(-1, len(l)), l) for l in torch.from_numpy(lam).split(50)]).numpy()


def references_at_test_draws(obj):
    """At the test draws: the optimal values (from the saved exact solves) and the losses of the best
    static plan."""
    return load_exact("test")["h"][:TEST_SIZE], static_plan_losses(obj, draw_lambdas(TEST_SIZE, TEST_SEED))


def method_of(run, tuned):
    """What identifies the run's method: every setting except the tuned ones and the training seed."""
    return tuple((k, run[k]) for k in SETTINGS if k not in tuned and k != "run")


def tuning_groups(runs, tuned):
    """{method: its tuning runs}. Only runs with run = 0 are tuning runs."""
    groups = defaultdict(list)
    for r in runs:
        if r["run"] == 0:
            groups[method_of(r, tuned)].append(r)
    return dict(groups)


def best_on_validation(group):
    """The run with the lowest mean validation loss at its last checkpoint; None if every run diverged.
    Test losses are not read."""
    stable = [r for r in group if not r["diverged"]]
    return min(stable, key=lambda r: r["val"][-1].mean()) if stable else None


def other_seeds(runs, chosen):
    """The runs with the settings of `chosen` and another training seed."""
    return [r for r in runs if r["run"] != 0 and method_of(r, ()) == method_of(chosen, ())]


def at_edge(chosen, group, tuned):
    """The tuned settings whose chosen value is the smallest or largest tried: the grid should be extended
    there. gamma = 0 is not an edge."""
    edges = []
    for k in tuned:
        values = sorted({r[k] for r in group})
        if len(values) > 1 and chosen[k] in (values[0], values[-1]) and not (k == "gamma" and chosen[k] == 0):
            edges.append(k)
    return edges


def late_change(run):
    """Percent by which the mean validation loss fell over the last fifth of the steps (negative: it rose).
    Near zero means that more steps would change little."""
    means, steps = run["val"].mean(1), run["checkpoints"]
    before = np.interp(0.8 * steps[-1], steps, means)   # interpolated if 80% of the steps is not a checkpoint
    return 100 * (before - means[-1]) / means[-1]


def loss_statistics(test, h_star, h_static):
    """Summaries of one proxy's losses at the test draws, given the optimal values and the losses of the
    best static plan at the same draws. Suboptimality is loss minus optimal value.
      rel_subopt  mean suboptimality / mean optimal value, in percent
      share       share of the value of knowing lambda that the proxy captures, in percent:
                  (loss of the static plan - loss of the proxy) / (loss of the static plan - optimal value)
    """
    subopt = test - h_star
    return dict(test_loss=test.mean(), rel_subopt=100 * subopt.mean() / h_star.mean(),
                share=100 * (h_static - test).mean() / (h_static - h_star).mean(),
                median_subopt=np.median(subopt), worst_subopt=subopt.max())


def tail_statistics(subopt):
    """Summaries of the upper tail of one proxy's suboptimality over a set of draws: the 90th, 95th and
    99th percentiles, the mean of the worst 5% of the draws, and the worst draw."""
    ordered = np.sort(subopt)
    worst_5 = ordered[-max(1, round(0.05 * len(ordered))):]
    return dict(p90=np.percentile(subopt, 90), p95=np.percentile(subopt, 95), p99=np.percentile(subopt, 99),
                worst_5_mean=worst_5.mean(), worst_subopt=ordered[-1])


def paired_difference(test_a, test_b):
    """Mean of the draw-by-draw difference a - b of two proxies' losses on the same test draws, and its
    standard error across draws."""
    d = test_a - test_b
    return d.mean(), d.std(ddof=1) / len(d) ** 0.5
