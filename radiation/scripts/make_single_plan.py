"""The best single plan: the one plan with the smallest expected loss when lambda is ignored. It is the
benchmark that a proxy has to beat. Writes results/best_single_plan.npy.

  python -m scripts.make_single_plan
"""
import numpy as np

from radproxy.lbfgs import best_single_plan
from radproxy.objective import RadiationObjective
from radproxy.proxy import load_probe_plans

obj = RadiationObjective()
plan, expected = best_single_plan(obj, load_probe_plans()[:, 1].numpy())   # start: the optimal plan at the middle lambda
np.save("results/best_single_plan.npy", plan)
print(f"best single plan: expected loss {expected:.4f}")
