"""Gather the solves in results/exact (one file each, from scripts.solve_exact) and compare them with
the solves saved in the repo, results/exact_solves.npz.

  python -m scripts.pack_exact            # check and compare; changes nothing
  python -m scripts.pack_exact --write    # check, compare, then replace results/exact_solves.npz

Stops with an error if a solve is missing, if a solve was computed at the wrong lambda, or (without --write)
if an optimal value differs from the saved one by more than 1e-5 of its size. Solves on different
computers are not identical: on 12/27/2026, a laptop and the USC cluster agreed to 5e-8 of the optimal
value, and the plans to 7e-4 of their length. Use --write after changing h or the distribution of lambda.
"""
import argparse
import os

import numpy as np

from radproxy.lbfgs import EXACT_FILE, load_exact
from scripts.solve_exact import set_lambdas, set_names

TOLERANCE = 1e-5   # allowed difference in optimal value from the saved solves, relative

ap = argparse.ArgumentParser()
ap.add_argument("--write", action="store_true", help=f"replace {EXACT_FILE}")
ap.add_argument("--folder", default="results/exact")
args = ap.parse_args()

rows, missing, wrong_lambda = [], [], []
for name in set_names():
    for i, lam in enumerate(set_lambdas(name)):
        path = f"{args.folder}/{name}/{i:04d}.npz"
        if not os.path.exists(path):
            missing.append(path)
            continue
        solve = dict(np.load(path))
        if not np.array_equal(solve["lam"], lam):
            wrong_lambda.append(path)
        rows.append(dict(solve, set=name, number=i))
print(f"{len(rows)} solves in {args.folder}, {len(missing)} missing, {len(wrong_lambda)} at the wrong lambda")
for label, paths in [("missing", missing), ("wrong lambda (solved before a change?)", wrong_lambda)]:
    if paths:
        raise SystemExit(f"{label}: {paths[:10]}{' ...' if len(paths) > 10 else ''}")

# Solves from before 12/27/2026 do not record where they ran.
keys = ["set", "number", "lam", "x", "h", "gap", "seconds"]
keys += [k for k in ("machine", "cpu", "cores", "threads") if all(k in row for row in rows)]
new = {key: np.array([row[key] for row in rows]) for key in keys}
print(f"largest certified gap: {new['gap'].max():.1e} ({100 * (new['gap'] / new['h']).max():.2f}% of the optimal value)")

if os.path.exists(EXACT_FILE):
    print(f"\nCompared with {EXACT_FILE} (dx: difference of the plans, relative to their length):")
    print(f"{'set':>14s} {'solves':>6s} {'mean h, new':>12s} {'mean h, saved':>13s} {'max |dh| / h':>12s} {'max dx':>8s}")
    worst = 0.0
    for name in set_names():
        saved, keep = load_exact(name), new["set"] == name
        h, x = new["h"][keep], new["x"][keep]
        if len(saved["h"]) != len(h) or not np.array_equal(saved["lam"], new["lam"][keep]):
            print(f"{name:>14s} {keep.sum():6d}   the saved solves are at other lambdas")
            worst = np.inf
            continue
        dh = np.abs(h - saved["h"]) / saved["h"]
        dx = np.linalg.norm(x - saved["x"], axis=1) / np.linalg.norm(saved["x"], axis=1)
        print(f"{name:>14s} {keep.sum():6d} {h.mean():12.4f} {saved['h'].mean():13.4f} {dh.max():12.1e} {dx.max():8.1e}")
        worst = max(worst, dh.max())
    if worst > TOLERANCE and not args.write:
        raise SystemExit(f"\nThe optimal values differ from the saved ones by more than {TOLERANCE:g}. If h or the "
                         f"distribution of lambda changed on purpose, rerun with --write.")
    print(f"\nThe optimal values agree with the saved ones to {worst:.0e}." if worst <= TOLERANCE else "")
elif not args.write:
    raise SystemExit(f"{EXACT_FILE} does not exist; rerun with --write to create it.")

if args.write:
    np.savez_compressed(EXACT_FILE, **new)
    print(f"wrote {EXACT_FILE}: {os.path.getsize(EXACT_FILE) / 1e6:.0f} MB")
