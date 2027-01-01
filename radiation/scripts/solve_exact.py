"""Solve the exact problem at a set of lambdas: the test draws, or where the plug-in prototypes need it.
Writes results/exact/<set>/<number>.npz, one file per solve. scripts.pack_exact then gathers them.

  python -m scripts.solve_exact all                            # every set: 375 solves
  python -m scripts.solve_exact all --task 3 --num-tasks 20    # solves 3, 23, 43, ... of the 375
  python -m scripts.solve_exact test                           # one set: the 200 test draws
  python -m scripts.solve_exact gradient_q5                    # one set: the plug-in prototypes for
                                                               #   results/centers/gradient_q5.npz
  python -m scripts.solve_exact test --time-one                # time test draw 0; saves nothing
  python -m scripts.solve_exact large_test --task 3 --num-tasks 100   # not part of "all": the 1,800 draws
                                                               #   that the large test set adds to the test draws
"""
import argparse
import os
import time
from glob import glob

import numpy as np
import torch

from radproxy.lbfgs import optimal_plan
from radproxy.objective import LARGE_TEST_SIZE, TEST_SEED, TEST_SIZE, RadiationObjective, draw_lambdas
from radproxy.provenance import provenance


def set_names():
    """"test", then the name of every file in results/centers."""
    return ["test"] + sorted(os.path.basename(f)[:-4] for f in glob("results/centers/*.npz"))


def set_lambdas(name):
    """The lambdas of one set, one per row. "large_test" holds the draws of the large test set after the
    test draws; it is solved only for the tails (scripts.evaluate_tails), so "all" leaves it out."""
    if name == "test":
        return draw_lambdas(TEST_SIZE, TEST_SEED)
    if name == "large_test":
        return draw_lambdas(LARGE_TEST_SIZE, TEST_SEED)[TEST_SIZE:]
    return np.load(f"results/centers/{name}.npz")["lambdas"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set", help="all, test, large_test, or the name of a file in results/centers")
    ap.add_argument("--data", default="data")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--time-one", action="store_true", help="solve only the first one and do not save it")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Reuse saved solves. Only safe if h and the distribution of lambda have not changed.")
    args = ap.parse_args()

    todo = [(name, i, lam) for name in (set_names() if args.set == "all" else [args.set])
            for i, lam in enumerate(set_lambdas(name))]
    todo = todo[:1] if args.time_one else todo[args.task::args.num_tasks]
    if args.skip_existing:
        todo = [(name, i, lam) for name, i, lam in todo if not os.path.exists(f"results/exact/{name}/{i:04d}.npz")]
    obj = RadiationObjective(args.data)
    where = provenance()

    for name, i, lam in todo:
        start = time.time()
        x, h_star = optimal_plan(obj, lam, np.zeros(obj.n))
        seconds = time.time() - start
        gap = obj.optimality_gap(torch.from_numpy(x), torch.from_numpy(lam))
        print(f"{name} {i}: h* = {h_star:.6f}, certified gap {gap:.1e}, {seconds:.0f}s"
              + (f" on {where['threads']} threads, {where['cores']} cores ({where['cpu']})" if args.time_one else ""), flush=True)
        if not args.time_one:
            os.makedirs(f"results/exact/{name}", exist_ok=True)
            np.savez(f"results/exact/{name}/{i:04d}.npz", x=x, lam=lam, h=h_star, gap=gap, seconds=seconds, **where)
