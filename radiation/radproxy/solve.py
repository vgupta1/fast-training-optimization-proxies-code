"""Reference solves with CVXPY. lambda is a cp.Parameter, so the model is compiled once."""
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from .instance import RIDGE, THRESHOLDS, WEIGHT


def build(inst):
    """Returns (problem, x, lam). Set lam.value (total Gy) and solve."""
    x = cp.Variable(inst.n, nonneg=True)
    y = cp.Variable(inst.m)                            # dose per fraction; D appears only once
    lam = cp.Parameter(len(THRESHOLDS), nonneg=True)   # total Gy
    iP = inst.idx["PTV"]
    over, under = (cp.Variable(len(iP), nonneg=True) for _ in range(2))
    used = inst.voxel_w > 0
    cons = [y == inst.D @ x, y[iP] - inst.p <= over, inst.p - y[iP] <= under]
    obj = [cp.sum_squares(cp.multiply(np.sqrt(inst.voxel_w[used]), y[used])),
           inst.w_over / len(iP) * cp.sum_squares(over),
           inst.w_under / len(iP) * cp.sum_squares(under),
           cp.sum_squares(inst.Q @ x), RIDGE / 2 * cp.sum_squares(x)]
    for j, (k, s, _, _) in enumerate(THRESHOLDS):
        i = inst.idx[s]
        a = sp.csr_matrix((np.ones(len(i)), (np.arange(len(i)), i)), shape=(len(i), inst.m))
        if k == "mean":
            a = sp.csr_matrix(inst.mean_row[s][None, :]) @ a
        e = cp.Variable(a.shape[0], nonneg=True)
        obj.append(WEIGHT / a.shape[0] * cp.sum_squares(e))
        cons.append(a @ y - lam[j] / inst.nf <= e)
    prob = cp.Problem(cp.Minimize(cp.sum(obj)), cons)
    assert prob.is_dcp(dpp=True)
    return prob, x, lam
