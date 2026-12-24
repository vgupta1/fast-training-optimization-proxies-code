"""Compare the runs in results/training on the test draws, after choosing the sharpness and step size of
each method on the validation draws.

  python -m scripts.summarize_training

A method is (centers, plug-in or learned, start, center of the penalty, gamma). If the exact solves of the
test draws exist (results/exact/test), also prints the relative suboptimality (mean suboptimality / mean
optimal value) and the share of the value of knowing lambda that the proxy captures:
(loss of the best single plan - loss of the proxy) / (loss of the best single plan - optimal value).
"""
from collections import defaultdict
from glob import glob

import numpy as np
import torch

from radproxy.objective import TEST_SEED, RadiationObjective, draw_lambdas

runs = [np.load(f) for f in sorted(glob("results/training/*.npz"))]
test_size = runs[0]["test"].shape[1]
exact = sorted(glob("results/exact/test/*.npz"))[:test_size]
h_star = np.array([np.load(f)["h"] for f in exact]) if len(exact) == test_size else None

obj = RadiationObjective()
single = torch.from_numpy(np.load("results/best_single_plan.npy"))[:, None]
lam = torch.from_numpy(draw_lambdas(test_size, TEST_SEED))
with torch.no_grad():
    h_single = torch.cat([obj.loss(single.expand(-1, len(l)), l) for l in lam.split(50)]).numpy()

methods = defaultdict(list)
for r in runs:
    kind = "plug-in" if r["steps"] == 0 else f"learned from {r['start']}, toward {r['center']}"
    methods[(str(r["centers"]), kind, float(r["gamma"]))].append(r)

print(f"{len(runs)} runs, {test_size} test draws. Best single plan: test loss {h_single.mean():.2f}"
      + (f"; optimal value {h_star.mean():.2f}" if h_star is not None else "; no exact solves of the test draws yet"))
print(f"{'centers':>14s} {'prototypes':>34s} {'gamma':>6s} {'sharp':>6s} {'step':>5s} {'val loss':>9s} "
      f"{'test loss':>10s} {'(se)':>7s} {'worst':>8s} {'rel subopt %':>12s} {'share %':>8s}")
for (centers, kind, gamma), group in sorted(methods.items()):
    best = min(group, key=lambda r: r["val"][-1].mean() if not r["diverged"] else np.inf)
    test = best["test"][-1]
    line = (f"{centers:>14s} {kind:>34s} {gamma:6g} {float(best['sharpness']):6g} {float(best['step']):5g} "
            f"{best['val'][-1].mean():9.2f} {test.mean():10.2f} {test.std(ddof=1) / len(test) ** 0.5:7.2f} {test.max():8.1f}")
    if h_star is not None:
        line += (f" {100 * (test - h_star).mean() / h_star.mean():12.1f}"
                 f" {100 * (h_single - test).mean() / (h_single - h_star).mean():8.1f}")
    print(line)
