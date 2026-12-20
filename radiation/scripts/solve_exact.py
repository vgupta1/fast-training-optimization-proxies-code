"""Solve the exact problem at a set of lambdas: the test draws, or where the plug-in prototypes need it.
Writes results/exact/<set>/<number>.npz. To finish a job that stopped early, add --skip-existing.

  python -m scripts.solve_exact test --only 0                 # one solve, for timing
  python -m scripts.solve_exact test --task 3 --num-tasks 20  # test draws 3, 23, 43, ...
  python -m scripts.solve_exact gradient_q5                   # plug-in prototypes for results/centers/gradient_q5.npz
"""
import argparse
import os

import numpy as np
import torch

from radproxy.exact_solver import build_problem
from radproxy.objective import RadiationObjective, draw_lambdas

TEST_SEED = 20261218

ap = argparse.ArgumentParser()
ap.add_argument("set", help="test, or the name of a file in results/centers")
ap.add_argument("--data", default="data")
ap.add_argument("--test-size", type=int, default=200)
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--num-tasks", type=int, default=1)
ap.add_argument("--only", type=int, help="solve just this one")
ap.add_argument("--solver", default="GUROBI", help="GUROBI, or CLARABEL (free)")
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
problem, x, lam = build_problem(obj)

options = {}
if args.solver == "GUROBI":   # barrier method, no crossover
    options = dict(Method=2, Crossover=0, Threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 0)))

for i in todo:
    lam.value = lambdas[i]
    problem.solve(solver=args.solver, verbose=(i == todo[0]), **options)
    seconds = problem.solver_stats.solve_time

    # Check with our own h: same value, zero projected gradient, and a certified optimality gap.
    plan = torch.tensor(np.maximum(x.value, 0), requires_grad=True)
    h = obj.loss(plan[:, None], torch.from_numpy(lambdas[i:i + 1])).sum()
    h.backward()
    step = plan - torch.relu(plan - plan.grad)
    proj_grad = step.norm().item()
    gap = obj.optimality_gap(plan, torch.from_numpy(lambdas[i]))

    np.savez(f"{out}/{i:04d}.npz", x=plan.detach().numpy(), lam=lambdas[i], h=h.item(), solver_value=problem.value,
             proj_grad=proj_grad, gap=gap, seconds=seconds, solver=args.solver, status=problem.status)
    print(f"{args.set} {i}: {problem.status}  h={h.item():.6f}  solver value={problem.value:.6f}  "
          f"gap<={gap:.1e}  proj grad={proj_grad:.1e}  {seconds:.0f}s", flush=True)
