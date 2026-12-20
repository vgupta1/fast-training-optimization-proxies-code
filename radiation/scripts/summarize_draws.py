"""Summarize results/exact/test: solve times, how often each threshold binds, and how well one fixed plan does.

  python -m scripts.summarize_draws
"""
import argparse
from glob import glob

import numpy as np
import torch

from radproxy.objective import NAMES, RadiationObjective

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
args = ap.parse_args()

obj = RadiationObjective(args.data)
runs = [np.load(f) for f in sorted(glob("results/exact/test/*.npz"))]
column = lambda key: np.array([r[key] for r in runs])
plans, lambdas = torch.from_numpy(column("x")), torch.from_numpy(column("lam"))
h_star, seconds = column("h"), column("seconds")

print(f"{len(runs)} draws, status: {', '.join(set(column('status')))}")
print(f"solve time: median {np.median(seconds):.0f}s, max {seconds.max():.0f}s")
print(f"largest projected gradient: {column('proj_grad').max():.1e}")
print(f"largest certified optimality gap: {column('gap').max():.1e}")
print(f"optimal value: mean {h_star.mean():.1f}, min {h_star.min():.1f}, max {h_star.max():.1f}")

excess = torch.cat([obj.max_excess(x[:, None], l[None, :]) for x, l in zip(plans, lambdas)]).numpy()
print(f"\n{'threshold':>20s} {'binds (% of draws)':>20s} {'median excess when binding (Gy)':>33s}")
for name, e in zip(NAMES, excess.T):
    binds = e > 0.01
    print(f"{name:>20s} {100 * binds.mean():20.1f} {np.median(e[binds]) if binds.any() else 0:33.2f}")

average_plan = plans.mean(0)[:, None]
h = np.array([obj.loss(average_plan, l[None, :]).item() for l in lambdas])
print(f"\nUsing the average optimal plan for every lambda: mean loss {h.mean():.1f}, "
      f"{100 * (h.mean() / h_star.mean() - 1):.1f}% above the mean optimal value")
