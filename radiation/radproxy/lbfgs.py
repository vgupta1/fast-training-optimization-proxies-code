"""Exact solves: minimize a smooth convex function of a plan x >= 0 with L-BFGS-B.

h(., lambda) is smooth and strongly convex, so this finds the global optimum, in 30 to 60 seconds on two
cores. RadiationObjective.optimality_gap certifies each solution. On 12/19/2026 we also checked it against
an interior-point solver (Clarabel, through CVXPY): the optimal values agreed to 8 digits on four draws.

The solves that the experiments use are saved in results/exact_solves.npz (written by scripts.pack_exact),
one row each:
  set      "test" for the test draws, or the name of a file in results/centers for plug-in prototypes
  number   the position within the set: test draw 0, 1, ...; or the number of the center
  lam, x   the thresholds and the optimal plan
  h, gap   the optimal value and the certified optimality gap
  seconds  how long the solve took
  machine, cpu, cores, threads    where it ran (solves since 12/28/2026)

The large test set (the test draws and 1,800 more) is only for evaluating proxies, so we keep its optimal
values but not its plans: results/large_test_values.npz (written by scripts.pack_large_test_set), with lam, h,
gap and seconds as above, one row per draw.
"""
import numpy as np
import torch
from scipy.optimize import minimize

from .objective import THRESHOLDS, WEIGHT, SparseProduct

EXACT_FILE = "results/exact_solves.npz"
LARGE_TEST_FILE = "results/large_test_values.npz"


def load_exact(set_name):
    """The saved exact solves of one set, ordered by number: a dictionary of arrays."""
    saved = np.load(EXACT_FILE)
    rows = np.flatnonzero(saved["set"] == set_name)
    rows = rows[np.argsort(saved["number"][rows])]
    return {key: saved[key][rows] for key in saved.files}


def minimize_nonnegative(f, x0):
    """Minimize f over x >= 0, starting from x0. f takes and returns tensors. Returns (x, f(x))."""
    def value_and_gradient(x):
        x = torch.tensor(x, requires_grad=True)
        value = f(x)
        value.backward()
        return value.item(), x.grad.numpy()

    result = minimize(value_and_gradient, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(x0),
                      options=dict(maxiter=2000, maxfun=4000, maxcor=30, ftol=1e-10, gtol=1e-5))
    return result.x, result.fun


def optimal_plan(obj, lam, x0):
    """The optimal plan for one lambda (16 numbers), and h*(lambda)."""
    lam = torch.as_tensor(lam)[None, :]
    return minimize_nonnegative(lambda x: obj.loss(x[:, None], lam)[0], x0)


def expected_loss(obj, x):
    """E h(x, lambda) under P_lambda for one plan x (a tensor), without sampling: h is a sum over
    thresholds, each uniform on its range [a, b], and
    E (y - lambda)_+^2 = ((y - a)_+^3 - (y - b)_+^3) / (3 (b - a))."""
    never = torch.full((1, len(THRESHOLDS)), 1e6, dtype=torch.float64)   # thresholds that are never exceeded
    total = obj.loss(x[:, None], never)[0]
    dose = SparseProduct.apply(x[:, None], obj.t_D, obj.t_Dt)[:, 0]
    for kind, s, low, high in THRESHOLDS:
        y = dose[obj.t_idx[s]]
        if kind == "mean":
            y = (obj.t_mean_row[s] @ y)[None]
        a, b = low / obj.fractions, high / obj.fractions
        total = total + WEIGHT * ((torch.relu(y - a) ** 3 - torch.relu(y - b) ** 3) / (3 * (b - a))).mean()
    return total


def best_static_plan(obj, x0):
    """The best static plan: the one plan, used for every lambda, with the smallest expected loss under
    P_lambda. Returns it and that expected loss."""
    return minimize_nonnegative(lambda x: expected_loss(obj, x), x0)
