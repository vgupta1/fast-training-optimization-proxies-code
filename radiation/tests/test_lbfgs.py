"""Run from radiation/:  python -m pytest"""
import numpy as np
import pytest
import torch

from radproxy.lbfgs import optimal_plan
from radproxy.objective import HIGH, LOW, RadiationObjective


def test_matches_exact_solver():
    """Starting from zero, L-BFGS finds the optimal value found by an interior-point solver (Clarabel)
    at the middle lambda, and the solution is certified."""
    obj = RadiationObjective()
    lam = (LOW + HIGH) / 2
    x, h_star = optimal_plan(obj, lam, np.zeros(obj.n))
    assert h_star == pytest.approx(87.2246, abs=1e-3)
    assert obj.optimality_gap(torch.from_numpy(x), torch.from_numpy(lam)) < 1e-2
