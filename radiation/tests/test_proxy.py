"""Run from radiation/:  python -m pytest"""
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
