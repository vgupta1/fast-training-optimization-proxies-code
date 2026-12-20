"""The exact problem min_{x >= 0} h(x, lambda) in CVXPY. Must match RadiationObjective.loss."""
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from .objective import RIDGE, THRESHOLDS, WEIGHT


def build_problem(obj):
    """Returns (problem, x, lam). lam is a CVXPY parameter (total Gy): set lam.value, then solve.
    CVXPY compiles the model only once, at the first solve."""
    x = cp.Variable(obj.n, nonneg=True)
    dose = cp.Variable(obj.m)
    lam = cp.Parameter(len(THRESHOLDS))

    tumor = dose[obj.idx["PTV"]]
    under, over = cp.Variable(tumor.size, nonneg=True), cp.Variable(tumor.size, nonneg=True)
    constraints = [dose == obj.D @ x, under >= obj.p - tumor, over >= tumor - obj.p]
    organs = obj.organ_w > 0
    terms = [obj.w_under / tumor.size * cp.sum_squares(under),
             obj.w_over / tumor.size * cp.sum_squares(over),
             cp.sum_squares(cp.multiply(np.sqrt(obj.organ_w[organs]), dose[organs])),
             cp.sum_squares(obj.Q @ x),
             RIDGE / 2 * cp.sum_squares(x)]

    for j, (kind, s, _, _) in enumerate(THRESHOLDS):
        idx = obj.idx[s]
        A = sp.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), obj.m))
        if kind == "mean":
            A = sp.csr_matrix(obj.mean_row[s][None, :]) @ A
        excess = cp.Variable(A.shape[0], nonneg=True)
        constraints.append(excess >= A @ dose - lam[j] / obj.fractions)
        terms.append(WEIGHT / A.shape[0] * cp.sum_squares(excess))

    return cp.Problem(cp.Minimize(cp.sum(terms)), constraints), x, lam
