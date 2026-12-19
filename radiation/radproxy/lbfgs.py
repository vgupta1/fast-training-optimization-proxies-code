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


def best_single_plan(obj, lam_values, x0):
    """The single plan with the smallest expected loss, and that expected loss. h is a sum over
    thresholds, so the expectation depends only on the distribution of each threshold by itself, even
    when they are correlated. lam_values (16 x K) holds K equally likely values of each threshold."""
    never = torch.full((1, len(THRESHOLDS)), 1e6, dtype=torch.float64)   # thresholds that are never exceeded
    lam_values = torch.from_numpy(lam_values) / obj.fractions

    def expected_loss(x):
        total = obj.loss(x[:, None], never)[0]
        dose = SparseProduct.apply(x[:, None], obj.t_D, obj.t_Dt)[:, 0]
        for (kind, s, _, _), values in zip(THRESHOLDS, lam_values):
            y = dose[obj.t_idx[s]]
            if kind == "mean":
                y = (obj.t_mean_row[s] @ y)[None]
            voxels = len(y)
            y = y[y > values.min()]
            total = total + WEIGHT / voxels * torch.relu(y[:, None] - values).square().mean(1).sum()
        return total

    return minimize_nonnegative(expected_loss, x0)
