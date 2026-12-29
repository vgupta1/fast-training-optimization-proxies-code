"""The proxy: a mixture of prototypes, x_hat(lambda) = sum_k phi_k(lambda) b_k with every b_k >= 0.

1. Embed lambda in a low-dimensional space (by default: gradients of h, then PCA).
2. Run k-means there. Its q centers c_k define phi_k(lambda) = softmax_k(-s ||e(lambda) - c_k||^2).
3. The prototypes b_k are learned, or "plug-in": the optimal plan at the draw of lambda nearest to c_k.

The weights phi are nonnegative and sum to one, so x_hat(lambda) >= 0.
"""
import numpy as np
import torch
from scipy.cluster.vq import kmeans2

from .objective import HIGH, LOW, THRESHOLDS, WEIGHT, draw_lambdas


class ScaledLambda:
    """Embedding 1: lambda itself, each threshold divided by the width of its range."""

    def __call__(self, lam):
        return (lam - torch.from_numpy(LOW)) / torch.from_numpy(HIGH - LOW)


class GradientEmbedding:
    """Embedding 2: the gradients of h(x, lambda) in x at the three probe plans, stacked (3n numbers),
    then PCA: projected on the principal directions V.

    Only the threshold penalties make the gradient depend on lambda. At a probe plan with dose y, the
    gradient of a max-dose penalty is D^T c with c_v = 2 WEIGHT / |V_s| (y_v - lambda)_+, so its
    projection is (D V)^T c. We compute D V once, so evaluating the embedding needs no product with D.

    Why distances between gradients: near an optimum, using the optimal plan for lambda' at lambda costs
    about (1/2) dg^T H^{-1} dg, where dg is the difference of the two gradients and H the Hessian of h.
    We use ||dg||^2, which omits H^{-1}.
    """

    def __init__(self, obj, V):
        self.fractions = obj.fractions
        # One term per (probe plan, threshold): doses that can exceed lambda_j, and their rows of D V.
        self.terms = []
        for x, V_probe in zip(load_probe_plans().T, V.split(obj.n)):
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


def load_embedding(obj, name):
    """The embedding named in a centers file: "lambda", or "gradient" with the saved PCA directions."""
    if name == "lambda":
        return ScaledLambda()
    if name == "gradient":
        return GradientEmbedding(obj, torch.from_numpy(np.load("results/gradient_directions.npy")))
    raise ValueError(f"unknown embedding: {name}")


def load_probe_plans():
    """The optimal plans at the strictest, middle and loosest lambda: n x 3."""
    return torch.from_numpy(np.load("data/probe_plans.npy"))


def stacked_gradients(obj, lam):
    """Gradients of h(x, lambda) in x at the three probe plans, for each row of lam: batch x 3n."""
    columns = []
    for x in load_probe_plans().T:
        rows = []
        for l in lam.split(50):
            X = x[:, None].repeat(1, len(l)).requires_grad_()
            obj.loss(X, l).sum().backward()
            rows.append(X.grad.T)
        columns.append(torch.cat(rows))
    return torch.cat(columns, dim=1)


def principal_directions(obj, dim=10, draws=500, seed=1):
    """PCA of the stacked gradients over draws of lambda: 3n x dim."""
    G = stacked_gradients(obj, torch.from_numpy(draw_lambdas(draws, seed)))
    return torch.linalg.svd(G - G.mean(0), full_matrices=False).Vh[:dim].T


def kmeans_centers(embed, q, draws=5000, seed=2):
    """k-means on embedded draws of lambda. Returns the centers (q x dim) and, for the plug-in
    prototypes, the draw of lambda nearest to each center within its cluster (q x 16)."""
    lam = draw_lambdas(draws, seed)
    z = embed(torch.from_numpy(lam)).numpy()
    best = np.inf
    for restart in range(10):
        centers, label = kmeans2(z, q, iter=300, minit="++", seed=restart)
        cost = ((z - centers[label]) ** 2).sum()
        if cost < best:
            best, best_centers = cost, centers
    distance = ((z[:, None, :] - best_centers[None]) ** 2).sum(2)
    other_cluster = distance > distance.min(1, keepdims=True)
    distance[other_cluster] = np.inf
    return best_centers, lam[distance.argmin(0)]


def random_centers(embed, q, seed):
    """q random draws of lambda as centers; the plug-in lambdas are the draws themselves. Same return
    values as kmeans_centers."""
    lam = draw_lambdas(q, seed)
    return embed(torch.from_numpy(lam)).numpy(), lam


class PrototypeProxy(torch.nn.Module):
    """x_hat(lambda) = B phi(lambda). The columns of B are the prototypes."""

    def __init__(self, embed, centers, sharpness, prototypes):
        super().__init__()
        self.embed = embed
        self.register_buffer("centers", torch.from_numpy(centers))
        self.B = torch.nn.Parameter(prototypes.clone())
        # Distances are measured relative to the typical gap between neighboring centers, so that one
        # tuning grid for the sharpness covers every embedding and every q. Equal sharpness does NOT
        # mean equal blending.
        gaps = torch.cdist(self.centers, self.centers).square().fill_diagonal_(np.inf).amin(0)
        scale = sharpness / gaps.mean() if len(centers) > 1 else torch.tensor(1.0)
        self.register_buffer("scale", scale)

    def weights(self, lam):
        """phi(lambda): batch x q."""
        return torch.softmax(-self.scale * torch.cdist(self.embed(lam), self.centers).square(), dim=1)

    def forward(self, lam):
        """Plans: n x batch."""
        return self.B @ self.weights(lam).T
