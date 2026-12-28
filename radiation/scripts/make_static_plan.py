"""The best static plan: the one plan, used for every lambda, with the smallest expected loss. It is the
benchmark that a proxy has to beat. Writes results/best_static_plan.npy.

  python -m scripts.make_static_plan
"""
import numpy as np

from radproxy.lbfgs import best_static_plan
from radproxy.objective import RadiationObjective
from radproxy.proxy import load_probe_plans

obj = RadiationObjective()
plan, expected = best_static_plan(obj, load_probe_plans()[:, 1].numpy())   # start: the optimal plan at the middle lambda
np.save("results/best_static_plan.npy", plan)
print(f"best static plan: expected loss {expected:.4f}")
