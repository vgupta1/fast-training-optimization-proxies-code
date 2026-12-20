"""Solve the exact problem at a set of lambdas: the test draws, or where the plug-in prototypes need it.
Writes results/exact/<set>/<number>.npz. To finish a job that stopped early, add --skip-existing.

  python -m scripts.solve_exact test --only 0                 # one solve, for timing
  python -m scripts.solve_exact test --task 3 --num-tasks 20  # test draws 3, 23, 43, ...
  python -m scripts.solve_exact gradient_q5                   # plug-in prototypes for results/centers/gradient_q5.npz
"""
import argparse
import os
import time

import numpy as np
import torch

from radproxy.lbfgs import optimal_plan
from radproxy.objective import RadiationObjective, draw_lambdas

TEST_SEED = 20261218

ap = argparse.ArgumentParser()
ap.add_argument("set", help="test, or the name of a file in results/centers")
ap.add_argument("--data", default="data")
ap.add_argument("--test-size", type=int, default=200)
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--num-tasks", type=int, default=1)
ap.add_argument("--only", type=int, help="solve just this one")
ap.add_argument("--skip-existing", action="store_true",
                help="Reuse saved solves. Only safe if h and the distribution of lambda have not changed.")
args = ap.parse_args()

out = f"results/exact/{args.set}"
os.makedirs(out, exist_ok=True)
if args.set == "test":
    lambdas = draw_lambdas(args.test_size, TEST_SEED)
else:
    lambdas = np.load(f"results/centers/{args.set}.npz")["lambdas"]
todo = range(args.task, len(lambdas), args.num_tasks) if args.only is None else [args.only]
if args.skip_existing:
    todo = [i for i in todo if not os.path.exists(f"{out}/{i:04d}.npz")]
obj = RadiationObjective(args.data)

for i in todo:
    start = time.time()
    x, h_star = optimal_plan(obj, lambdas[i], np.zeros(obj.n))
    seconds = time.time() - start
    gap = obj.optimality_gap(torch.from_numpy(x), torch.from_numpy(lambdas[i]))
    np.savez(f"{out}/{i:04d}.npz", x=x, lam=lambdas[i], h=h_star, gap=gap, seconds=seconds)
    print(f"{args.set} {i}: h* = {h_star:.6f}, certified gap {gap:.1e}, {seconds:.0f}s", flush=True)
