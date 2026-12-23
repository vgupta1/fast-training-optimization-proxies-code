"""Summarize results/exact/test: solve times, how often each threshold binds, and how far the best single
plan is from optimal.

  python -m scripts.summarize_draws
"""
import argparse
from glob import glob

import numpy as np
import torch

from radproxy.lbfgs import best_single_plan
from radproxy.objective import NAMES, RadiationObjective

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
args = ap.parse_args()

obj = RadiationObjective(args.data)
runs = [np.load(f) for f in sorted(glob("results/exact/test/*.npz"))]
column = lambda key: np.array([r[key] for r in runs])
plans, lambdas = torch.from_numpy(column("x")), torch.from_numpy(column("lam"))
h_star, seconds = column("h"), column("seconds")

print(f"{len(runs)} draws")
low, q25, q50, q75, q90, high = np.percentile(seconds, [0, 25, 50, 75, 90, 100])
print(f"solve time in seconds (other solves may have been running): min {low:.0f}, quartiles {q25:.0f} / {q50:.0f} / "
      f"{q75:.0f}, 90th percentile {q90:.0f}, max {high:.0f}; mean {seconds.mean():.0f}")
print(f"correlation of solve time with the optimal value: {np.corrcoef(seconds, h_star)[0, 1]:.2f}")
print(f"largest certified optimality gap: {column('gap').max():.1e}")
print(f"optimal value: mean {h_star.mean():.1f}, min {h_star.min():.1f}, max {h_star.max():.1f}")

excess = torch.cat([obj.max_excess(x[:, None], l[None, :]) for x, l in zip(plans, lambdas)]).numpy()
print(f"\n{'threshold':>20s} {'binds (% of draws)':>20s} {'median excess when binding (Gy)':>33s}")
for name, e in zip(NAMES, excess.T):
    binds = e > 0.01
    print(f"{name:>20s} {100 * binds.mean():20.1f} {np.median(e[binds]) if binds.any() else 0:33.2f}")

single, expected = best_single_plan(obj, plans.mean(0).numpy())
np.save("results/best_single_plan.npy", single)
h = np.array([obj.loss(torch.from_numpy(single)[:, None], l[None, :]).item() for l in lambdas])
gap = h - h_star
print(f"\nBest single plan: expected loss {expected:.2f} (exact), {h.mean():.2f} on these draws")
print(f"suboptimality: mean {gap.mean():.2f} (standard error {gap.std(ddof=1) / len(gap) ** 0.5:.2f}), "
      f"median {np.median(gap):.2f}, largest {gap.max():.1f}")
print(f"relative suboptimality (mean suboptimality / mean optimal value): {100 * gap.mean() / h_star.mean():.1f}%")
