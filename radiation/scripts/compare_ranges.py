"""How much can adapting to lambda gain, for different ranges of the thresholds?

For each choice of ranges: find the best single plan, then solve exactly at random draws of lambda and
report how far the single plan is from optimal. Prints a summary and writes results/ranges/<name>.csv.

  python -m scripts.compare_ranges               # both choices, 24 draws each: about 25 minutes on a laptop
"""
import argparse
import os

import numpy as np
import torch

from radproxy.lbfgs import best_single_plan, optimal_plan
from radproxy.objective import HIGH, LOW, NAMES, RadiationObjective
from radproxy.proxy import load_probe_plans

# Distance-based ranges. Structures that touch the tumor never get a limit below the 60 Gy prescription;
# the outer rings, where planners have more freedom, get +/- 20%.
low, high = LOW.copy(), HIGH.copy()
for name in ("max_HEART", "max_LUNG_R", "max_LUNGS_NOT_GTV", "max_RIND_0"):
    low[NAMES.index(name)], high[NAMES.index(name)] = 60, 72
for name, limit in (("max_RIND_2", 54), ("max_RIND_3", 51), ("max_RIND_4", 45)):
    low[NAMES.index(name)], high[NAMES.index(name)] = 0.8 * limit, 1.2 * limit
RANGES = {"current": (LOW, HIGH), "distance": (low, high)}

ap = argparse.ArgumentParser()
ap.add_argument("--ranges", nargs="+", default=list(RANGES), choices=list(RANGES))
ap.add_argument("--draws", type=int, default=24)
args = ap.parse_args()

os.makedirs("results/ranges", exist_ok=True)
obj = RadiationObjective()
start = load_probe_plans()[:, 1].numpy()
u = np.random.default_rng(4242).uniform(size=(args.draws, len(LOW)))   # the same draws for every choice

for name in args.ranges:
    low, high = RANGES[name]
    single, expected = best_single_plan(obj, low, high, start)
    print(f"\n{name}: best single plan has expected loss {expected:.2f}", flush=True)
    rows = []
    for lam in low + (high - low) * u:
        _, h_star = optimal_plan(obj, lam, single)
        h_single = obj.loss(torch.from_numpy(single)[:, None], torch.from_numpy(lam)[None, :]).item()
        rows.append((h_star, h_single - h_star))
        print(f"  draw {len(rows)}: optimal {h_star:.2f}, single plan {h_single - h_star:.2f} worse", flush=True)
    h_star, gap = np.array(rows).T
    np.savetxt(f"results/ranges/{name}.csv", rows, delimiter=",", header="h_star,single_plan_gap", comments="", fmt="%.6f")
    print(f"{name}: mean optimal value {h_star.mean():.1f}; gap of the best single plan: mean {gap.mean():.2f} "
          f"(standard error {gap.std(ddof=1) / len(gap) ** 0.5:.2f}), or {100 * gap.mean() / h_star.mean():.1f}%; "
          f"largest {gap.max():.1f}", flush=True)
