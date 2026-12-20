"""Run from radiation/:  python -m pytest"""
import numpy as np
import pytest
import torch

from radproxy.objective import HIGH, LOW, RadiationObjective, draw_lambdas
from radproxy.proxy import load_probe_plans


@pytest.fixture(scope="module")
def obj():
    return RadiationObjective("data")


def test_known_values(obj):
    """Optimal values at the strictest, middle and loosest lambda (L-BFGS, 12/20/2026; the middle one also
    by an interior-point solver)."""
    lam = torch.from_numpy(np.stack([LOW, (LOW + HIGH) / 2, HIGH]))
    assert obj.loss(load_probe_plans(), lam).numpy() == pytest.approx([565.930, 87.225, 85.847], abs=2e-3)


def test_all_thresholds_active(obj):
    """Every beamlet at 1.5 exceeds all 16 thresholds. Value confirmed 12/19/2026 by the CVXPY model and by
    a separate calculation from the data files."""
    x = torch.full((obj.n, 1), 1.5, dtype=torch.float64)
    lam = torch.from_numpy((LOW + HIGH) / 2)[None, :]
    assert (obj.max_excess(x, lam) > 0).all()
    assert obj.loss(x, lam).item() == pytest.approx(34347895.07778, rel=1e-9)


def test_gradient(obj):
    """Autograd matches finite differences along a random direction, at a plan where penalties are active."""
    rng = np.random.default_rng(0)
    x = torch.tensor(1.2 * np.load("data/probe_plans.npy")[:, [1]], requires_grad=True)
    v = torch.from_numpy(rng.standard_normal((obj.n, 1)))
    lam = torch.from_numpy(draw_lambdas(1, seed=0))
    obj.loss(x, lam).sum().backward()
    with torch.no_grad():
        fd = (obj.loss(x + 1e-6 * v, lam) - obj.loss(x - 1e-6 * v, lam)).item() / 2e-6
    assert (x.grad * v).sum().item() == pytest.approx(fd, rel=1e-5)
