"""Run from radiation/:  python -m pytest"""
import numpy as np
import pytest

from radproxy.lbfgs import optimal_plan
from radproxy.objective import HIGH, LOW, RadiationObjective


def test_matches_exact_solver():
    """Starting from zero, L-BFGS finds Clarabel's optimal value at the middle lambda."""
    obj = RadiationObjective()
    _, h_star = optimal_plan(obj, (LOW + HIGH) / 2, np.zeros(obj.n))
    assert h_star == pytest.approx(87.225, abs=2e-3)
