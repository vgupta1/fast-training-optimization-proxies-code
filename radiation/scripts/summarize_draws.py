"""Summarize the saved exact solves of the test draws (results/exact_solves.npz): solve times, how often each
threshold binds, and how far the best single plan (results/best_single_plan.npy) is from optimal.

  python -m scripts.summarize_draws
"""
import argparse
import numpy as np
import torch

from radproxy.lbfgs import expected_loss
from radproxy.objective import NAMES, RadiationObjective
from radproxy.saved import load_exact

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
args = ap.parse_args()

obj = RadiationObjective(args.data)
test = load_exact("test")
plans, lambdas = torch.from_numpy(test["x"]), torch.from_numpy(test["lam"])
h_star, seconds = test["h"], test["seconds"]

print(f"{len(h_star)} draws")
low, q25, q50, q75, q90, high = np.percentile(seconds, [0, 25, 50, 75, 90, 100])
print(f"solve time in seconds (other solves may have been running): min {low:.0f}, quartiles {q25:.0f} / {q50:.0f} / "
      f"{q75:.0f}, 90th percentile {q90:.0f}, max {high:.0f}; mean {seconds.mean():.0f}")
print(f"correlation of solve time with the optimal value: {np.corrcoef(seconds, h_star)[0, 1]:.2f}")
print(f"largest certified optimality gap: {test['gap'].max():.1e}")
print(f"optimal value: mean {h_star.mean():.1f}, min {h_star.min():.1f}, max {h_star.max():.1f}")

excess = torch.cat([obj.max_excess(x[:, None], l[None, :]) for x, l in zip(plans, lambdas)]).numpy()
print(f"\n{'threshold':>20s} {'binds (% of draws)':>20s} {'median excess when binding (Gy)':>33s}")
for name, e in zip(NAMES, excess.T):
    binds = e > 0.01
    print(f"{name:>20s} {100 * binds.mean():20.1f} {np.median(e[binds]) if binds.any() else 0:33.2f}")

single = torch.from_numpy(np.load("results/best_single_plan.npy"))
expected = expected_loss(obj, single).item()
h = np.array([obj.loss(single[:, None], l[None, :]).item() for l in lambdas])
gap = h - h_star
print(f"\nBest single plan: expected loss {expected:.2f} (exact), {h.mean():.2f} on these draws")
print(f"suboptimality: mean {gap.mean():.2f} (standard error {gap.std(ddof=1) / len(gap) ** 0.5:.2f}), "
      f"median {np.median(gap):.2f}, largest {gap.max():.1f}")
print(f"relative suboptimality (mean suboptimality / mean optimal value): {100 * gap.mean() / h_star.mean():.1f}%")
