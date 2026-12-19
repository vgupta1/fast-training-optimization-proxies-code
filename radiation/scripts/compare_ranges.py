"""How much can adapting to lambda gain, for different distributions P_lambda?

For each distribution: find the best single plan, then solve exactly at random draws of lambda and
report how far the single plan is from optimal. Writes results/ranges/<name>.csv.

  python -m scripts.compare_ranges                    # all of them
  python -m scripts.compare_ranges --only ends focus
"""
import argparse
import os

import numpy as np
import torch

from radproxy.lbfgs import best_single_plan, optimal_plan
from radproxy.objective import HIGH, LOW, NAMES, RadiationObjective
from radproxy.proxy import load_probe_plans

LIMIT_ONLY = slice(5, 16)   # the thresholds whose range is limit +/- 10%
# Groups of max-dose thresholds for "focus".
GROUPS = [["max_HEART"], ["max_LUNG_L", "max_LUNG_R", "max_LUNGS_NOT_GTV"],
          ["max_RIND_0", "max_RIND_1"], ["max_RIND_2", "max_RIND_3", "max_RIND_4"]]


# Each distribution maps independent uniforms u (draws x 16) to positions in [0, 1] within the ranges
# (0 = strictest, 1 = loosest).
def uniform(u):
    return u


def ends(u):
    """Independent, with more mass near both ends of each range: Beta(1/2, 1/2)."""
    return np.sin(np.pi * u / 2) ** 2


def two_level(u):
    """Independent: each threshold is either at its strictest or at its loosest value."""
    return (u > 0.5).astype(float)


def focus(u):
    """The planner is strict on one group of structures at a time (lowest third of the range) and more
    relaxed on the other groups (upper two thirds)."""
    position = u.copy()
    chosen = (u[:, 0] * len(GROUPS)).astype(int)   # max_PTV hardly matters, so its uniform picks the group
    for g, names in enumerate(GROUPS):
        v = u[:, NAMES.index(names[0])]            # one value for the whole group
        position[:, [NAMES.index(s) for s in names]] = np.where(chosen == g, v / 3, 1 / 3 + 2 * v / 3)[:, None]
    return position


middle = (LOW + HIGH) / 2
low15, high15 = LOW.copy(), HIGH.copy()
low15[LIMIT_ONLY], high15[LIMIT_ONLY] = 0.85 * middle[LIMIT_ONLY], 1.15 * middle[LIMIT_ONLY]
DISTRIBUTIONS = {"ends": (LOW, HIGH, ends),
                 "two_level": (LOW, HIGH, two_level),
                 "focus": (LOW, HIGH, focus),
                 "uniform15": (low15, high15, uniform),
                 "uniform10": (LOW, HIGH, uniform)}

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="+", default=list(DISTRIBUTIONS), choices=list(DISTRIBUTIONS))
ap.add_argument("--draws", type=int, default=24)
args = ap.parse_args()

os.makedirs("results/ranges", exist_ok=True)
obj = RadiationObjective()
start = load_probe_plans()[:, 1].numpy()
u = np.random.default_rng(4242).uniform(size=(args.draws, len(LOW)))   # the same draws for every choice
u_many = np.random.default_rng(1).uniform(size=(20000, len(LOW)))

summary = []
for name in args.only:
    low, high, position = DISTRIBUTIONS[name]
    many = np.sort(low + (high - low) * position(u_many), axis=0)
    single, expected = best_single_plan(obj, many[250::500].T.copy(), start)   # 40 quantiles per threshold
    h_star, gap = [], []
    for lam in low + (high - low) * position(u):
        h_star.append(optimal_plan(obj, lam, single)[1])
        gap.append(obj.loss(torch.from_numpy(single)[:, None], torch.from_numpy(lam)[None, :]).item() - h_star[-1])
        print(f"{name} {len(gap)}: optimal {h_star[-1]:.2f}, single plan {gap[-1]:.2f} worse", flush=True)
        np.savetxt(f"results/ranges/{name}.csv", np.array([h_star, gap]).T, delimiter=",",
                   header="h_star,single_plan_gap", comments="", fmt="%.6f")
    gap, n = np.array(gap), len(gap)
    summary.append(f"{name:>10s} {expected:20.1f} {np.mean(h_star):13.1f} {gap.mean():9.2f} "
                   f"{gap.std() / max(n - 1, 1) ** 0.5:10.2f} {100 * gap.mean() / np.mean(h_star):6.1f}% {gap.max():8.1f}")

print(f"\n{'':>10s} {'single plan E loss':>20s} {'mean optimal':>13s} {'mean gap':>9s} {'std error':>10s} {'gap %':>7s} {'largest':>8s}")
print("\n".join(summary))
