"""The radiation therapy objective h(x, lambda), its parameters, and the distribution of lambda.

x      beamlet intensities (n = 6,004 of them), x >= 0
D x    dose PER FRACTION in each voxel (the treatment has 30 fractions), as in PortPy
lambda 16 dose thresholds, TOTAL dose in Gy; h divides them by the number of fractions

h(x, lambda) = tumor underdose and overdose + organ doses + smoothness        (= h_0)
             + one squared penalty per threshold for exceeding it

PortPy imposes the max-dose limits as hard constraints. We penalize the squared excess AVERAGED over
the structure's voxels, so a few voxels can exceed a limit by several Gy at little cost.
"""
import json
import warnings

import numpy as np
import scipy.sparse as sp
import torch

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")

PRESCRIPTION = 60.0  # tumor dose, total Gy
WEIGHT = 1e5         # weight of every threshold penalty (PortPy's tumor underdose weight)

# h is strongly convex in x with constant MU, for every lambda: MU is the smallest eigenvalue of
# 2 (D^T diag(organ_w) D + Q^T Q), the Hessian of the organ and smoothness terms, rounded down. The other
# terms are convex. Specific to this patient's data.
MU = 0.00186

# (kind, structure, low, high): P_lambda draws each threshold uniformly from [low, high].
# Goal-to-limit range where the protocol has a goal; limit +/- 15% otherwise.
THRESHOLDS = [
    ("max", "PTV", 66, 69),
    ("max", "CORD", 48, 50),
    ("mean", "ESOPHAGUS", 21, 34),
    ("mean", "HEART", 20, 27),
    ("mean", "LUNGS_NOT_GTV", 20, 21),
    ("max", "ESOPHAGUS", 0.85 * 66, 1.15 * 66),
    ("max", "HEART", 0.85 * 66, 1.15 * 66),
    ("max", "LUNG_L", 0.85 * 66, 1.15 * 66),
    ("max", "LUNG_R", 0.85 * 66, 1.15 * 66),
    ("max", "LUNGS_NOT_GTV", 0.85 * 66, 1.15 * 66),
    ("max", "SKIN", 0.85 * 60, 1.15 * 60),
    ("max", "RIND_0", 0.85 * 66, 1.15 * 66),    # rings around the tumor, nearest first
    ("max", "RIND_1", 0.85 * 63, 1.15 * 63),
    ("max", "RIND_2", 0.85 * 54, 1.15 * 54),
    ("max", "RIND_3", 0.85 * 51, 1.15 * 51),
    ("max", "RIND_4", 0.85 * 45, 1.15 * 45),
]
NAMES = [f"{kind}_{s}" for kind, s, _, _ in THRESHOLDS]
LOW = np.array([t[2] for t in THRESHOLDS], dtype=float)
HIGH = np.array([t[3] for t in THRESHOLDS], dtype=float)


# Seeds for the three sets of draws, which must stay separate: the test draws are only for reporting, the
# validation draws only for tuning (sharpness, step size), and training uses fresh draws at every step.
TEST_SEED = 20261218
VALIDATION_SEED = 20261223
TRAINING_SEED = 20261224   # plus the number of the training run
TEST_SIZE = 200            # the test draws have exact solves (results/exact_solves.npz)
LARGE_TEST_SIZE = 2000     # the test draws and 1,800 more from the same seed, for the tails of the
                           # suboptimality (optimal values in results/large_test_values.npz)
VALIDATION_SIZE = 200


def sample_lambdas(rng, count):
    """The next `count` independent draws from P_lambda, one per row, from the generator rng. This is the
    only place that defines P_lambda: fixed sets (draw_lambdas) and training batches both call it."""
    return rng.uniform(LOW, HIGH, size=(count, len(LOW)))


def draw_lambdas(count, seed):
    """A fixed set of draws from P_lambda, one per row. With the same seed, a larger count only adds rows."""
    return sample_lambdas(np.random.default_rng(seed), count)


def to_torch(A):
    """SciPy CSR matrix -> PyTorch CSR matrix."""
    return torch.sparse_csr_tensor(A.indptr, A.indices, A.data, size=A.shape)


class SparseProduct(torch.autograd.Function):
    """A @ X for a constant sparse A. PyTorch's built-in rule gives the same gradient, but is about 15
    times slower for a single plan; storing the transpose makes the backward pass fast."""

    @staticmethod
    def forward(ctx, X, A, At):
        ctx.At = At
        return A @ X

    @staticmethod
    def backward(ctx, G):
        return ctx.At @ G, None, None


class RadiationObjective:
    def __init__(self, data_dir="data"):
        meta = json.load(open(f"{data_dir}/meta.json"))
        z = np.load(f"{data_dir}/structures.npz")
        self.fractions = meta["num_fractions"]
        self.p = PRESCRIPTION / self.fractions

        # PortPy's weights.
        terms = meta["opt_params"]["objective_functions"]
        weight = {t["type"]: t["weight"] for t in terms if t["type"] != "quadratic"}
        organ_weight = {t["structure_name"]: t["weight"] for t in terms if t["type"] == "quadratic"}
        self.w_under = weight["quadratic-underdose"]
        self.w_over = weight["quadratic-overdose"]

        # Keep only the voxels that appear in some term, and renumber them.
        # idx[s] = the rows of D in structure s.
        structures = sorted(set(organ_weight) | {s for _, s, _, _ in THRESHOLDS})
        keep = np.unique(np.concatenate([z["idx_" + s] for s in structures]))
        self.idx = {s: np.searchsorted(keep, z["idx_" + s]) for s in structures}
        self.D = sp.load_npz(f"{data_dir}/D.npz").tocsr()[keep]
        self.m, self.n = self.D.shape

        # Organ doses: sum_v organ_w[v] * dose_v^2.
        self.organ_w = np.zeros(self.m)
        for s, w in organ_weight.items():
            self.organ_w[self.idx[s]] += w / len(self.idx[s])

        # Smoothness: ||Q x||^2, with PortPy's separate weights for the two beamlet directions.
        Qx, Qy = sp.load_npz(f"{data_dir}/Qx.npz"), sp.load_npz(f"{data_dir}/Qy.npz")
        w = weight["smoothness-quadratic"]
        Q = sp.vstack([np.sqrt(0.6 * w / meta["num_cols"]) * Qx,
                       np.sqrt(0.4 * w / meta["num_rows"]) * Qy]).tocsr()
        self.Q = Q[np.diff(Q.indptr) > 0]   # drop empty rows

        # Mean dose of structure s = mean_row[s] @ dose[idx[s]]: volume-weighted over the whole
        # structure, with zero dose in the part outside the dose grid.
        self.mean_row = {}
        for kind, s, _, _ in THRESHOLDS:
            if kind == "mean":
                v = z["vol_" + s]
                self.mean_row[s] = v / v.sum() * meta["structures"][s]["fraction_in_grid"]

        # PyTorch copies, used by loss().
        self.t_D, self.t_Dt = to_torch(self.D), to_torch(self.D.T.tocsr())
        self.t_Q, self.t_Qt = to_torch(self.Q), to_torch(self.Q.T.tocsr())
        self.t_idx = {s: torch.from_numpy(i) for s, i in self.idx.items()}
        self.t_organ_w = torch.from_numpy(self.organ_w)
        self.t_mean_row = {s: torch.from_numpy(a) for s, a in self.mean_row.items()}

    def over_thresholds(self, Y, lam):
        """Yields, per threshold, (dose - lambda)_+ per fraction: (voxels or 1) x batch."""
        for j, (kind, s, _, _) in enumerate(THRESHOLDS):
            dose = Y[self.t_idx[s]]
            if kind == "mean":
                dose = self.t_mean_row[s][None, :] @ dose
            yield torch.relu(dose - lam[:, j] / self.fractions)

    def loss(self, X, lam):
        """h for a batch of plans X (n x batch) at thresholds lam (batch x 16). Returns batch values."""
        Y = SparseProduct.apply(X, self.t_D, self.t_Dt)
        tumor = Y[self.t_idx["PTV"]]
        h = (self.w_under * torch.relu(self.p - tumor).square().mean(0)
             + self.w_over * torch.relu(tumor - self.p).square().mean(0)
             + self.t_organ_w @ Y.square()
             + SparseProduct.apply(X, self.t_Q, self.t_Qt).square().sum(0))
        for e in self.over_thresholds(Y, lam):
            h = h + WEIGHT * e.square().mean(0)
        return h

    def optimality_gap(self, x, lam):
        """Certified upper bound on h(x, lam) - h*(lam) for one plan x >= 0 and one lambda. By strong
        convexity h(y) >= h(x) + g^T (y - x) + (MU / 2) ||y - x||^2, with g the gradient at x;
        minimize the right-hand side over y >= 0."""
        x = x.detach().requires_grad_()
        self.loss(x[:, None], lam[None, :]).sum().backward()
        step = torch.relu(x - x.grad / MU) - x
        return -(x.grad @ step + MU / 2 * step @ step).item()

    def max_excess(self, X, lam):
        """Largest amount (total Gy) by which each plan exceeds each threshold: batch x 16, zero if none."""
        Y = self.t_D @ X
        return torch.stack([self.fractions * e.amax(0) for e in self.over_thresholds(Y, lam)], dim=1)
