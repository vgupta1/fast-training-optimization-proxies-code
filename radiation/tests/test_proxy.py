"""Run from radiation/:  python -m pytest"""
from glob import glob

import numpy as np
import pytest
import torch

from radproxy.objective import RadiationObjective, draw_lambdas
from radproxy.proxy import (GradientEmbedding, PrototypeProxy, ScaledLambda, equispaced_centers, kmeans_centers,
                            principal_directions, stacked_gradients)


def test_gradient_embedding():
    """The embedding is the projection of the stacked gradients on V, up to a constant shift."""
    obj = RadiationObjective()
    V = principal_directions(obj, draws=50)
    lam = torch.from_numpy(draw_lambdas(20, seed=3))
    z, projected = GradientEmbedding(obj, V)(lam), stacked_gradients(obj, lam) @ V
    assert torch.allclose(z - z.mean(0), projected - projected.mean(0), atol=1e-6 * projected.std().item())


def test_plugin_lambdas():
    """Each plug-in lambda, once embedded, is nearer to its own center than to any other."""
    gradient = GradientEmbedding(RadiationObjective(), torch.from_numpy(np.load("results/gradient_directions.npy")))
    for path in glob("results/centers/*.npz"):
        saved = np.load(path)
        embed = gradient if "gradient" in path else ScaledLambda()
        distance = torch.cdist(embed(torch.from_numpy(saved["lambdas"])), torch.from_numpy(saved["centers"]))
        assert (distance.argmin(1) == torch.arange(len(distance))).all(), path


def test_sharpness():
    """With two centers, at one of them, the ratio of the weights is exp(-sharpness)."""
    lam = draw_lambdas(2, seed=0)
    centers = ScaledLambda()(torch.from_numpy(lam)).numpy()
    proxy = PrototypeProxy(ScaledLambda(), centers, sharpness=1.7, prototypes=torch.zeros(3, 2, dtype=torch.float64))
    w = proxy.weights(torch.from_numpy(lam[:1]))[0]
    assert (w[1] / w[0]).item() == pytest.approx(np.exp(-1.7))


def test_proxy():
    centers, _ = kmeans_centers(ScaledLambda(), q=4, draws=500)
    B = torch.rand(7, 4, dtype=torch.float64)
    lam = torch.from_numpy(draw_lambdas(6, seed=0))
    proxy = PrototypeProxy(ScaledLambda(), centers, sharpness=1.0, prototypes=B)
    w = proxy.weights(lam)
    assert (w >= 0).all() and torch.allclose(w.sum(1), torch.ones(6, dtype=torch.float64))
    assert torch.allclose(proxy(lam), B @ w.T)
    # A very sharp softmax returns the prototype of the nearest center; q = 1 is a single fixed plan.
    sharp = PrototypeProxy(ScaledLambda(), centers, sharpness=1e4, prototypes=B)
    nearest = torch.cdist(ScaledLambda()(lam), sharp.centers).argmin(1)
    assert torch.allclose(sharp(lam), B[:, nearest], atol=1e-3)
    single = PrototypeProxy(ScaledLambda(), equispaced_centers(1)[0], sharpness=1.0, prototypes=B[:, :1])
    assert torch.allclose(single(lam), B[:, :1].expand(7, 6))
