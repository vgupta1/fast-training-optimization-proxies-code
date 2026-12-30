"""Run from radiation/:  python -m pytest"""
import os

import numpy as np
import torch

from radproxy.objective import TRAINING_SEED, RadiationObjective, draw_lambdas
from radproxy.training import CURVATURE_FILE, curvature_bound, make_proxy, mixing_constant, run_path, sgd, unstable
from scripts.train import STOP_FACTOR, checkpoint_steps, train


def test_curvature_bound():
    """Gradients of h(., lambda) change by at most L times the change in the plan. The saved L is current."""
    obj = RadiationObjective()
    L = curvature_bound(obj)
    assert np.isclose(L, np.load(CURVATURE_FILE), rtol=1e-6)
    lam = torch.from_numpy(draw_lambdas(4, seed=0))
    torch.manual_seed(0)
    X = (0.05 * torch.rand(obj.n, 4, dtype=torch.float64)).requires_grad_()
    Z = (X + 0.01 * torch.randn(obj.n, 4, dtype=torch.float64)).detach().requires_grad_()
    obj.loss(X, lam).sum().backward()
    obj.loss(Z, lam).sum().backward()
    change = (X.grad - Z.grad).norm(dim=0) / (X - Z).norm(dim=0)
    assert (change <= L).all() and change.max() > 0.01 * L   # a bound, and not a vacuous one


def test_mixing_constant():
    """C is the largest eigenvalue of the average of phi phi^T: the squared largest singular value of the
    matrix of weights, divided by the number of draws. It is between 1/q and 1. On a fixed batch, gradients
    of the average loss in the prototypes B change by at most C L times the change in B, with C computed on
    that batch. The change in B is along the gradient, a direction of high curvature."""
    obj = RadiationObjective()
    proxy = make_proxy(obj, "gradient_q5", sharpness=3.0, start="plugin")
    lam = torch.from_numpy(draw_lambdas(16, seed=0))
    C, L = mixing_constant(proxy, lam), float(np.load(CURVATURE_FILE))
    with torch.no_grad():
        W = proxy.weights(lam).numpy()
    assert np.isclose(C, np.linalg.norm(W, 2) ** 2 / len(W)) and 1 / 5 <= C <= 1

    def gradient():
        proxy.B.grad = None
        obj.loss(proxy(lam), lam).mean().backward()
        return proxy.B.grad.clone()

    before = gradient()
    change_B = 0.01 * proxy.B.detach().norm() * before / before.norm()
    with torch.no_grad():
        proxy.B += change_B
    change = ((gradient() - before).norm() / change_B.norm()).item()
    assert 0.01 * C * L < change <= C * L


def test_sgd_step():
    """One step is B <- (B - step * (gradient of the batch loss + gamma (B - center)))_+. With a huge
    gamma and step 1 / (L + gamma), it lands on the center."""
    obj = RadiationObjective()
    proxy = make_proxy(obj, "gradient_q5", sharpness=1.0)
    torch.manual_seed(0)
    center = torch.rand(obj.n, 1, dtype=torch.float64)
    gamma = 1e12
    history = sgd(obj, proxy, gamma, 1 / (1e4 + gamma), steps=1, batch=2, run=0, center=center)
    assert history.shape == (1, 2) and (proxy.B >= 0).all()
    assert torch.allclose(proxy.B, center.expand(-1, 5), atol=1e-5)


def test_sgd_stops_at_checkpoint():
    """sgd calls at_checkpoint before the listed steps and stops when it returns False."""
    obj = RadiationObjective()
    proxy = make_proxy(obj, "gradient_q5", sharpness=1.0)
    seen = []
    history = sgd(obj, proxy, 0.0, 1e-6, steps=5, batch=2, run=0, center=0.0, checkpoints=[0, 2, 5],
                  at_checkpoint=lambda step: seen.append(step) or step < 2)
    assert seen == [0, 2] and len(history) == 2


def test_stop_rule():
    """A run stops when its validation objective exceeds the factor times its lowest value so far, or is
    not a number. A run that stops is saved as diverged, also when it stops at its last checkpoint."""
    assert not unstable([8.0, 2.0, 7.9], 4) and unstable([8.0, 2.0, 8.1], 4) and unstable([8.0, float("nan")], 4)
    config = dict(centers="gradient_q5", sharpness=3.0, step=60.0, steps=1, run=999)   # one step, far too large
    train(RadiationObjective(), config)
    saved = np.load(run_path(config))
    os.remove(run_path(config))
    objective = saved["val"].mean(1) + saved["penalty"]
    assert len(saved["train"]) == 1 and objective[-1] > STOP_FACTOR * objective[0] and saved["diverged"]


def test_training_draws():
    """Run r trains on the stream of draws with seed TRAINING_SEED + r, from the one sampler of P_lambda:
    a batch size of 2 for 3 steps uses the first 6 draws."""
    obj = RadiationObjective()
    proxy = make_proxy(obj, "gradient_q5", sharpness=1.0)
    lam = torch.from_numpy(draw_lambdas(6, TRAINING_SEED + 4))
    expected = [obj.loss(proxy(l), l).mean().item() for l in lam.split(2)]   # step size 0: the proxy does not move
    history = sgd(obj, proxy, 0.0, 0.0, steps=3, batch=2, run=4, center=0.0)
    assert np.allclose(history[:, 0], expected)


def test_checkpoint_steps():
    steps = checkpoint_steps(5000, 100)
    assert steps[0] == 0 and steps[-1] == 5000 and 4000 in steps and steps == sorted(set(steps)) and len(steps) <= 101
    assert checkpoint_steps(0, 100) == [0]
