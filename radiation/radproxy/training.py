"""Training the prototypes by projected SGD.

We minimize  F(B) = E h(B phi(lambda), lambda) + (gamma / 2) ||B - center||^2  over prototypes B >= 0.
Each step draws a fresh batch of lambdas, takes a gradient step, and sets the negative entries of B to zero.

The step size is  multiplier / (C L + gamma).  L bounds the curvature of h(., lambda) (curvature_bound) and
C is the largest eigenvalue of E[phi phi^T] (mixing_constant), so C L bounds the curvature of
B -> E h(B phi(lambda), lambda). Multiplier 1 is the step of our theorems. We tune the multiplier, because
the bound is loose: on 12/29/2026 the largest curvature at the plug-in prototypes was 0.11 to 0.20 of C L
in eight architectures, and short runs from zero were stable at multiplier 6 and unstable at 8 in two.
"""
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds

from .lbfgs import load_exact
from .objective import THRESHOLDS, TRAINING_SEED, WEIGHT, sample_lambdas
from .proxy import PrototypeProxy, load_embedding

CURVATURE_FILE = "results/curvature_bound.npy"   # L, written by scripts.make_curvature_bound

# The settings of a training run, other than its centers and sharpness, and their values when not given.
DEFAULTS = dict(gamma=0.0, step=1.0, start="zero", center="zero", steps=5000, batch=8, run=0)


def run_path(config):
    """The file of the training run with these settings (a dictionary; DEFAULTS fills in the rest)."""
    c = {**DEFAULTS, **config}
    return ("results/training/{centers}_{start}_sharp{sharpness:g}_gamma{gamma:g}_step{step:g}_{center}"
            "_T{steps}_b{batch}_run{run}.npz").format(**c)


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


def mixing_constant(proxy, lam):
    """C: the largest eigenvalue of the average of phi(lambda) phi(lambda)^T over the rows of lam.

    The Hessian in B of the average of h(B phi(lambda), lambda) is the average of (phi phi^T) kron H, with
    H the Hessian of h, so its largest eigenvalue is at most C L. C lies between 1/q and 1, and is near
    1/q when the prototypes share the weight evenly."""
    with torch.no_grad():
        W = proxy.weights(lam)
    return torch.linalg.eigvalsh(W.T @ W / len(W))[-1].item()


def make_proxy(obj, centers_name, sharpness, start="zero"):
    """The proxy for results/centers/<centers_name>.npz. Its prototypes start at "zero"; at "static", the
    best static plan (results/best_static_plan.npy); or at "plugin", the plug-in values: the saved optimal
    plans at the lambdas in the centers file (results/exact_solves.npz)."""
    saved = np.load(f"results/centers/{centers_name}.npz")
    B = torch.zeros(obj.n, len(saved["centers"]), dtype=torch.float64)
    if start == "static":
        B += torch.from_numpy(np.load("results/best_static_plan.npy"))[:, None]
    if start == "plugin":
        B += torch.from_numpy(load_exact(centers_name)["x"]).T
    return PrototypeProxy(load_embedding(obj, str(saved["embedding"])), saved["centers"], sharpness, B)


def losses(obj, proxy, lam):
    """h(x_hat(lambda), lambda) for each row of lam, without gradients."""
    with torch.no_grad():
        return torch.cat([obj.loss(proxy(l), l) for l in lam.split(50)]).numpy()


def penalty(proxy, gamma, center):
    return gamma / 2 * (proxy.B - center).square().sum()


def unstable(objective, factor):
    """Whether a run should stop, given its validation objective (loss plus penalty) at the checkpoints so
    far: the latest value exceeds factor times the lowest, or is not a number."""
    return not objective[-1] <= factor * min(objective)


def sgd(obj, proxy, gamma, step_size, steps, batch, run, center, checkpoints=(), at_checkpoint=None):
    """Projected SGD on proxy.B, in place, with a constant step size.

    Before each step listed in checkpoints (the value `steps` means after the last step), calls
    at_checkpoint(step) and stops if it returns False. Also stops if the loss is no longer finite.
    Returns the batch loss before each step taken, without and with the penalty: (steps taken) x 2."""
    rng = np.random.default_rng(TRAINING_SEED + run)
    history = []
    for step in range(steps + 1):
        if step in checkpoints and not at_checkpoint(step):
            break
        if step == steps:
            break
        lam = torch.from_numpy(sample_lambdas(rng, batch))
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
