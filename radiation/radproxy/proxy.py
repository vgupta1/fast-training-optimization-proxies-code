"""The proxy: a mixture of prototypes, x_hat(lambda) = sum_k phi_k(lambda) b_k with every b_k >= 0.

phi(lambda) = softmax of negative squared distances from lambda to q anchors, measured in an embedding.
The weights are nonnegative and sum to one, so x_hat(lambda) >= 0.
"""
import numpy as np
import torch
from scipy.cluster.vq import kmeans2

from .objective import HIGH, LOW, THRESHOLDS, WEIGHT, draw_lambdas

EMBEDDING_DIM = 10


class ScaledLambda:
    """Embedding 1: lambda itself, each threshold divided by the width of its range."""

    def __call__(self, lam):
        return (lam - torch.from_numpy(LOW)) / torch.from_numpy(HIGH - LOW)


class GradientEmbedding:
    """Embedding 2: the gradients of h(x, lambda) in x at three fixed probe plans, stacked, and
    projected on their top principal directions V over draws of lambda.

    Only the threshold penalties make the gradient depend on lambda. At a probe plan with dose y, the
    gradient of a max-dose penalty is D^T c with c_v = 2 WEIGHT / |V_s| (y_v - lambda)_+, so its
    projection is (D V)^T c. We compute D V once, so evaluating the embedding needs no product with D.
    """

    def __init__(self, obj, probe_plans, draws=500, seed=1):
        self.fractions = obj.fractions
        # Stacked gradients, one row per draw. Centering removes the terms that do not depend on lambda.
        lam = torch.from_numpy(draw_lambdas(draws, seed))
        G = torch.cat([probe_gradients(obj, x, lam) for x in probe_plans.T], dim=1)
        V = torch.linalg.svd(G - G.mean(0), full_matrices=False).Vh[:EMBEDDING_DIM].T

        # One term per (probe plan, threshold): doses that can exceed lambda_j, and their rows of D V.
        self.terms = []
        for x, V_probe in zip(probe_plans.T, V.split(obj.n)):
            y, DV = obj.t_D @ x, obj.t_D @ V_probe.contiguous()
            for j, (kind, s, low, _) in enumerate(THRESHOLDS):
                dose, rows = y[obj.t_idx[s]], DV[obj.t_idx[s]]
                if kind == "mean":
                    a = obj.t_mean_row[s][None, :]
                    dose, rows = a @ dose, a @ rows
                can_exceed = dose > low / obj.fractions
                if can_exceed.any():
                    self.terms.append((j, dose[can_exceed], 2 * WEIGHT / len(dose) * rows[can_exceed]))

    def __call__(self, lam):
        return sum(torch.relu(dose - lam[:, [j]] / self.fractions) @ rows for j, dose, rows in self.terms)


def probe_gradients(obj, x, lam):
    """Gradient of h(x, lambda) in x at one plan x, for each row of lam: batch x n."""
    rows = []
    for l in lam.split(50):
        X = x[:, None].repeat(1, len(l)).requires_grad_()
        obj.loss(X, l).sum().backward()
        rows.append(X.grad.T)
    return torch.cat(rows)


def kmeans_anchors(embed, q, draws=5000, seed=2):
    """q anchors: k-means on embedded draws of lambda, then the draw nearest to each center.
    (The plug-in prototypes need an actual lambda to solve at.)"""
    lam = draw_lambdas(draws, seed)
    z = embed(torch.from_numpy(lam)).numpy()
    best = np.inf
    for restart in range(10):
        centers, label = kmeans2(z, q, minit="++", seed=restart)
        cost = ((z - centers[label]) ** 2).sum()
        if cost < best:
            best, best_centers = cost, centers
    distance = ((z[:, None, :] - best_centers[None]) ** 2).sum(2)
    return lam[distance.argmin(0)]


def load_probe_plans():
    """The optimal plans at the strictest, middle and loosest lambda: n x 3."""
    return torch.from_numpy(np.load("data/probe_plans.npy"))


def equispaced_anchors(q):
    """q equally spaced points on the line from the strictest to the loosest lambda (q = 1: the middle)."""
    t = np.linspace(0, 1, q) if q > 1 else np.array([0.5])
    return LOW + t[:, None] * (HIGH - LOW)


class PrototypeProxy(torch.nn.Module):
    """x_hat(lambda) = B phi(lambda). The columns of B are the prototypes: optimal plans at the anchors
    (plug-in), or learned."""

    def __init__(self, embed, anchors, sharpness, prototypes):
        super().__init__()
        self.embed = embed
        self.z = embed(torch.from_numpy(anchors))
        self.B = torch.nn.Parameter(prototypes.clone())
        # Distances are measured relative to the typical gap between neighboring anchors, so the same
        # sharpness means the same thing for every embedding and every q.
        gaps = torch.cdist(self.z, self.z).square().fill_diagonal_(np.inf).amin(0)
        self.scale = sharpness / gaps.mean() if len(anchors) > 1 else 1.0

    def weights(self, lam):
        """phi(lambda): batch x q."""
        return torch.softmax(-self.scale * torch.cdist(self.embed(lam), self.z).square(), dim=1)

    def forward(self, lam):
        """Plans: n x batch."""
        return self.B @ self.weights(lam).T
