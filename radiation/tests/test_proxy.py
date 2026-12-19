"""Run from radiation/:  python -m pytest"""
import numpy as np
import torch

from radproxy.objective import RadiationObjective, draw_lambdas
from radproxy.proxy import (EMBEDDING_DIM, GradientEmbedding, PrototypeProxy, ScaledLambda, equispaced_anchors,
                            kmeans_anchors, load_probe_plans, probe_gradients)


def test_gradient_embedding():
    """Distances in the embedding match distances between the full stacked gradients."""
    obj, plans = RadiationObjective(), load_probe_plans()
    embed = GradientEmbedding(obj, plans, draws=100)
    lam = torch.from_numpy(draw_lambdas(20, seed=3))
    z = embed(lam)
    G = torch.cat([probe_gradients(obj, x, lam) for x in plans.T], dim=1)
    d, d_full = torch.cdist(z, z), torch.cdist(G, G)
    assert z.shape == (20, EMBEDDING_DIM)
    assert (d - d_full).abs().max() < 0.05 * d_full.max()


def test_proxy():
    anchors = kmeans_anchors(ScaledLambda(), q=4, draws=500)
    B = torch.rand(7, 4, dtype=torch.float64)
    lam = torch.from_numpy(draw_lambdas(6, seed=0))
    proxy = PrototypeProxy(ScaledLambda(), anchors, sharpness=1.0, prototypes=B)
    w = proxy.weights(lam)
    assert (w >= 0).all() and torch.allclose(w.sum(1), torch.ones(6, dtype=torch.float64))
    assert torch.allclose(proxy(lam), B @ w.T)
    # A very sharp softmax returns the prototype of the nearest anchor; q = 1 is a single fixed plan.
    sharp = PrototypeProxy(ScaledLambda(), anchors, sharpness=1e4, prototypes=B)
    assert torch.allclose(sharp(torch.from_numpy(anchors)), B)
    single = PrototypeProxy(ScaledLambda(), equispaced_anchors(1), sharpness=1.0, prototypes=B[:, :1])
    assert torch.allclose(single(lam), B[:, :1].expand(7, 6))
