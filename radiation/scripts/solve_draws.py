"""Solve the reference problem at random draws of lambda. One .npz per draw; finished draws are
skipped, so a job that stops early can simply be resubmitted.

  python scripts/solve_draws.py --only 0                 # one draw, for timing
  python scripts/solve_draws.py --task 3 --num-tasks 20  # every 20th draw, starting at 3
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from radproxy.instance import Instance, draw_lambdas
from radproxy.solve import build

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default=os.path.join(ROOT, "instance"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "draws"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--solver", default="GUROBI")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lams = draw_lambdas(a.n, a.seed)
    todo = [a.only] if a.only is not None else range(a.task, a.n, a.num_tasks)
    path = lambda i: os.path.join(a.out, f"draw_{i:04d}.npz")
    todo = [i for i in todo if not os.path.exists(path(i))]
    print("draws to solve:", todo, flush=True)
    if not todo:
        sys.exit()
    inst = Instance(a.instance)
    prob, x, lam = build(inst)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    opts = dict(Method=2, Crossover=0, Threads=threads) if a.solver == "GUROBI" else {}  # barrier
    for i in todo:
        lam.value = lams[i]
        t = time.time()
        prob.solve(solver=a.solver, verbose=(i == todo[0]), **opts)
        wall = time.time() - t
        xs = np.maximum(x.value, 0)
        h, g = inst.h(xs, lams[i], grad=True)
        pg = np.linalg.norm(xs - np.maximum(xs - g, 0))   # 0 at the exact optimum
        sec = prob.solver_stats.solve_time
        tmp = path(i) + ".tmp.npz"
        np.savez(tmp, x=xs, lam=lams[i], h=h, solver_value=prob.value, proj_grad=pg,
                 solver_seconds=sec, wall_seconds=wall, threads=threads, solver=a.solver,
                 status=prob.status, seed=a.seed)
        os.replace(tmp, path(i))
        print(f"draw {i}: {prob.status}  h={h:.6f}  solver value={prob.value:.6f}  "
              f"proj grad={pg:.1e}  solver {sec:.0f}s  wall {wall:.0f}s", flush=True)
