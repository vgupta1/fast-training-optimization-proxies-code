"""Run from radiation/:  python -m pytest"""
import numpy as np
import torch

from radproxy.objective import RadiationObjective, draw_lambdas
from radproxy.training import curvature_bound, make_proxy, sgd


def test_curvature_bound():
    """Gradients of h(., lambda) change by at most L times the change in the plan."""
    obj = RadiationObjective()
    L = curvature_bound(obj)
    lam = torch.from_numpy(draw_lambdas(4, seed=0))
    X = (0.05 * torch.rand(obj.n, 4, dtype=torch.float64)).requires_grad_()
    Z = (X + 0.01 * torch.randn(obj.n, 4, dtype=torch.float64)).detach().requires_grad_()
    obj.loss(X, lam).sum().backward()
    obj.loss(Z, lam).sum().backward()
    change = (X.grad - Z.grad).norm(dim=0) / (X - Z).norm(dim=0)
    assert (change <= L).all() and change.max() > 0.01 * L   # a bound, and not a vacuous one


def test_sgd_step():
    """One step is B <- (B - step * (gradient of the batch loss + gamma (B - center)))_+. With a huge
    gamma and step 1 / (L + gamma), it lands on the center."""
    obj = RadiationObjective()
    proxy = make_proxy(obj, "gradient_q5", sharpness=1.0)
    center = torch.rand(obj.n, 1, dtype=torch.float64)
    gamma = 1e12
    history = sgd(obj, proxy, gamma, 1 / (1e4 + gamma), steps=1, batch=2, run=0, center=center)
    assert history.shape == (1, 2) and (proxy.B >= 0).all()
    assert torch.allclose(proxy.B, center.expand(-1, 5), atol=1e-5)
