"""Gather the optimal values of the large test set into results/large_test_values.npz: the test draws
(from results/exact_solves.npz) and the 1,800 further draws (results/exact/large_test, one file per solve,
from `python -m scripts.solve_exact large_test`). Keeps the optimal values, not the plans.

  python -m scripts.pack_large_test_set

Stops with an error if a solve is missing or was computed at the wrong lambda.
"""
import os

import numpy as np

from radproxy.lbfgs import LARGE_TEST_FILE, load_exact
from radproxy.objective import LARGE_TEST_SIZE, TEST_SEED, TEST_SIZE, draw_lambdas

KEYS = ["h", "gap", "seconds"]

lam = draw_lambdas(LARGE_TEST_SIZE, TEST_SEED)
test = load_exact("test")
assert np.array_equal(test["lam"], lam[:TEST_SIZE])
values = {key: list(test[key]) for key in KEYS}

missing, wrong_lambda = [], []
for i in range(LARGE_TEST_SIZE - TEST_SIZE):
    path = f"results/exact/large_test/{i:04d}.npz"
    if not os.path.exists(path):
        missing.append(path)
        continue
    solve = np.load(path)
    if not np.array_equal(solve["lam"], lam[TEST_SIZE + i]):
        wrong_lambda.append(path)
    for key in KEYS:
        values[key].append(solve[key].item())
for label, paths in [("missing", missing), ("wrong lambda (solved before a change?)", wrong_lambda)]:
    if paths:
        raise SystemExit(f"{len(paths)} {label}: {paths[:10]}{' ...' if len(paths) > 10 else ''}")

h, gap, seconds = (np.array(values[key]) for key in KEYS)
np.savez(LARGE_TEST_FILE, lam=lam, h=h, gap=gap, seconds=seconds)
print(f"wrote {LARGE_TEST_FILE}: {len(h)} draws, optimal value mean {h.mean():.2f}, median {np.median(h):.2f}, "
      f"max {h.max():.2f}")
print(f"largest certified gap: {gap.max():.1e} ({100 * (gap / h).max():.2f}% of the optimal value)")
new = seconds[TEST_SIZE:]
print(f"seconds per solve, the {len(new)} new ones: median {np.median(new):.0f}, range {new.min():.0f} to {new.max():.0f}")
