"""Create data/probe_plans.npy (n x 3): the optimal plans at the strictest, middle and loosest lambda,
used by the gradient embedding. Rerun it, then make_centers.py, whenever h or the ranges change.

  python -m scripts.make_probe_plans
"""
import numpy as np

from radproxy.lbfgs import optimal_plan
from radproxy.objective import HIGH, LOW, RadiationObjective

obj = RadiationObjective()
plans = []
for name, lam in (("strictest", LOW), ("middle", (LOW + HIGH) / 2), ("loosest", HIGH)):
    x, h_star = optimal_plan(obj, lam, np.zeros(obj.n))
    print(f"{name}: h* = {h_star:.4f}", flush=True)
    plans.append(x)
np.save("data/probe_plans.npy", np.stack(plans, axis=1))
