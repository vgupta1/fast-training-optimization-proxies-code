"""Fast exact solves: minimize a smooth convex function of a plan x >= 0 with L-BFGS-B.

h(., lambda) is smooth and convex, so this finds the same optimum as exact_solver.py (Gurobi or
Clarabel), in about 30 seconds on two cores.
"""
import torch
from scipy.optimize import minimize

from .objective import THRESHOLDS, WEIGHT, SparseProduct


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


def best_single_plan(obj, low, high, x0):
    """The single plan with the smallest expected loss when the thresholds are independent and uniform
    on [low, high], and that expected loss. No sampling: for lambda uniform on [a, b],
    E (y - lambda)_+^2 = ((y - a)_+^3 - (y - b)_+^3) / (3 (b - a))."""
    never = torch.full((1, len(THRESHOLDS)), 1e6, dtype=torch.float64)   # thresholds that are never exceeded

    def expected_loss(x):
        total = obj.loss(x[:, None], never)[0]
        dose = SparseProduct.apply(x[:, None], obj.t_D, obj.t_Dt)[:, 0]
        for j, (kind, s, _, _) in enumerate(THRESHOLDS):
            y = dose[obj.t_idx[s]]
            if kind == "mean":
                y = (obj.t_mean_row[s] @ y)[None]
            a, b = low[j] / obj.fractions, high[j] / obj.fractions
            total = total + WEIGHT * ((torch.relu(y - a) ** 3 - torch.relu(y - b) ** 3) / (3 * (b - a))).mean()
        return total

    return minimize_nonnegative(expected_loss, x0)
