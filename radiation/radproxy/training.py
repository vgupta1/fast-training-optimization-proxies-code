"""Training the prototypes by projected SGD.

We minimize  F(B) = E h(B phi(lambda), lambda) + (gamma / 2) ||B - center||^2  over prototypes B >= 0.
Each step draws a fresh batch of lambdas, takes a gradient step of size step_multiplier / (L + gamma), and
sets the negative entries of B to zero. L bounds the curvature of h; mixing with weights phi that are
nonnegative and sum to one does not increase it. A step_multiplier above 1 is outside our theorems.
"""
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds

from .objective import HIGH, LOW, THRESHOLDS, WEIGHT, TRAINING_SEED
from .proxy import GradientEmbedding, PrototypeProxy, ScaledLambda


def curvature_bound(obj):
    """L: at least the largest eigenvalue of the Hessian of h(., lambda), for every plan and lambda.

    Every term of h is weight * (a^T x - c)_+^2 or weight * (a^T x)^2, with curvature at most
    2 * weight * a a^T. Adding all terms as if every penalty were active gives 2 A^T A; a tumor voxel is
    either under or over the prescription, so it gets the larger of its two weights."""
    w = obj.organ_w.copy()
    w[obj.idx["PTV"]] += max(obj.w_under, obj.w_over) / len(obj.idx["PTV"])
    mean_rows = []
    for kind, s, _, _ in THRESHOLDS:
        if kind == "max":
            w[obj.idx[s]] += WEIGHT / len(obj.idx[s])
        else:
            a = np.zeros(obj.m)
            a[obj.idx[s]] = np.sqrt(WEIGHT) * obj.mean_row[s]
            mean_rows.append(a)
    A = sp.vstack([sp.diags(np.sqrt(w)) @ obj.D, sp.csr_matrix(np.array(mean_rows)) @ obj.D, obj.Q])
    return 2 * svds(A, k=1, return_singular_vectors=False)[0] ** 2


def make_proxy(obj, centers_name, sharpness, start="zero"):
    """The proxy for results/centers/<centers_name>.npz. Its prototypes start at "zero"; at "single", the
    best single plan (results/best_single_plan.npy); or at "plugin", the plug-in values: the optimal plans
    in results/exact/<centers_name>/ (from scripts.solve_exact)."""
    centers = np.load(f"results/centers/{centers_name}.npz")["centers"]
    if centers_name.startswith("lambda"):
        embed = ScaledLambda()
    else:
        embed = GradientEmbedding(obj, torch.from_numpy(np.load("results/gradient_directions.npy")))
    B = torch.zeros(obj.n, len(centers), dtype=torch.float64)
    if start == "single":
        B += torch.from_numpy(np.load("results/best_single_plan.npy"))[:, None]
    if start == "plugin":
        for k in range(len(centers)):
            B[:, k] = torch.from_numpy(np.load(f"results/exact/{centers_name}/{k:04d}.npz")["x"])
    return PrototypeProxy(embed, centers, sharpness, B)


def losses(obj, proxy, lam):
    """h(x_hat(lambda), lambda) for each row of lam, without gradients."""
    with torch.no_grad():
        return torch.cat([obj.loss(proxy(l), l) for l in lam.split(50)]).numpy()


def penalty(proxy, gamma, center):
    return gamma / 2 * (proxy.B - center).square().sum()


def sgd(obj, proxy, gamma, step_size, steps, batch, run, center, checkpoints=(), at_checkpoint=None):
    """Projected SGD on proxy.B, in place. Calls at_checkpoint(step) before the steps listed in checkpoints
    (step = steps means after the last one). Returns the batch loss before each step, without and with the
    penalty: (steps taken) x 2. Stops early if the loss is no longer finite."""
    rng = np.random.default_rng(TRAINING_SEED + run)
    history = []
    for step in range(steps + 1):
        if step in checkpoints:
            at_checkpoint(step)
        if step == steps:
            break
        lam = torch.from_numpy(rng.uniform(LOW, HIGH, size=(batch, len(LOW))))
        loss = obj.loss(proxy(lam), lam).mean()
        total = loss + penalty(proxy, gamma, center)
        if not torch.isfinite(total):
            break
        proxy.B.grad = None
        total.backward()
        with torch.no_grad():
            proxy.B.copy_(torch.relu(proxy.B - step_size * proxy.B.grad))
        history.append((loss.item(), total.item()))
    return np.array(history).reshape(-1, 2)
