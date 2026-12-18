"""Summarize results/draws: solve times, how often each threshold binds, and how well one fixed plan does."""
import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from radproxy.instance import NAMES, Instance

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default=os.path.join(ROOT, "instance"))
    ap.add_argument("--draws", default=os.path.join(ROOT, "results", "draws"))
    a = ap.parse_args()
    runs = [np.load(f) for f in sorted(glob.glob(os.path.join(a.draws, "draw_????.npz")))]
    X, L = np.array([r["x"] for r in runs]), np.array([r["lam"] for r in runs])
    H = np.array([float(r["h"]) for r in runs])
    sec = np.array([float(r["solver_seconds"]) for r in runs])
    inst = Instance(a.instance)
    print(f"{len(runs)} draws; status: {sorted({str(r['status']) for r in runs})}")
    print(f"solver seconds: median {np.median(sec):.0f}, max {sec.max():.0f}")
    print(f"largest projected gradient {max(float(r['proj_grad']) for r in runs):.1e}")
    print(f"optimal value: min {H.min():.1f}, median {np.median(H):.1f}, max {H.max():.1f}\n")
    ex = np.array([[e.max() for e in inst.excess(x, l)] for x, l in zip(X, L)])
    print(f"{'threshold':>20s} {'binds (% of draws)':>19s} {'median excess when binding (Gy)':>32s}")
    for j, nm in enumerate(NAMES):
        b = ex[:, j] > 0.01
        print(f"{nm:>20s} {100 * b.mean():19.1f} {np.median(ex[b, j]) if b.any() else 0:32.2f}")
    # One fixed plan for every lambda: the average plan, and the best of the optimal plans found.
    sub = lambda x: np.array([inst.h(x, l) for l in L]) / H - 1
    show = lambda nm, s: print(f"{nm}: average {100 * s.mean():.1f}%, median {100 * np.median(s):.1f}%, worst {100 * s.max():.1f}%")
    print("\nSuboptimality of one fixed plan over the draws (relative to the optimum)")
    show("average of all plans", sub(X.mean(0)))
    S = [sub(x) for x in X[:20]]
    show("best of the first 20 plans", min(S, key=np.mean))
