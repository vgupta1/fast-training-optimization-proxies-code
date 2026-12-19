"""Solve the exact problem at random draws of lambda (the test set). Writes one file per draw.
Finished draws are skipped, so a job that stops early can simply be resubmitted.

  python -m scripts.solve_draws --only 0                 # one draw, for timing
  python -m scripts.solve_draws --task 3 --num-tasks 20  # draws 3, 23, 43, ...
"""
import argparse
import os

import numpy as np
import torch

from radproxy.exact_solver import build_problem
from radproxy.objective import RadiationObjective, draw_lambdas

SEED = 20261218

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results/draws")
ap.add_argument("--count", type=int, default=200, help="size of the whole test set")
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--num-tasks", type=int, default=1)
ap.add_argument("--only", type=int, help="solve just this draw")
ap.add_argument("--solver", default="GUROBI", help="GUROBI, or CLARABEL (free)")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
lambdas = draw_lambdas(args.count, SEED)
draws = range(args.task, args.count, args.num_tasks) if args.only is None else [args.only]
obj = RadiationObjective(args.data)
problem, x, lam = build_problem(obj)

options = {}
if args.solver == "GUROBI":   # barrier method, no crossover
    options = dict(Method=2, Crossover=0, Threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 0)))

for i in draws:
    path = f"{args.out}/draw_{i:04d}.npz"
    if os.path.exists(path):
        continue
    lam.value = lambdas[i]
    problem.solve(solver=args.solver, verbose=(i == draws[0]), **options)
    seconds = problem.solver_stats.solve_time

    # Check with our own h: same value, and zero projected gradient at the optimum.
    plan = torch.tensor(np.maximum(x.value, 0), requires_grad=True)
    h = obj.loss(plan[:, None], torch.from_numpy(lambdas[i:i + 1])).sum()
    h.backward()
    step = plan - torch.relu(plan - plan.grad)
    proj_grad = step.norm().item()

    np.savez(path, x=plan.detach().numpy(), lam=lambdas[i], h=h.item(), solver_value=problem.value,
             proj_grad=proj_grad, seconds=seconds, solver=args.solver, status=problem.status)
    print(f"draw {i}: {problem.status}  h={h.item():.6f}  solver value={problem.value:.6f}  "
          f"proj grad={proj_grad:.1e}  {seconds:.0f}s", flush=True)
