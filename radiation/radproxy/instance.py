"""The radiation instance: data, thresholds, and h(x, lambda) with its gradient.

Units. D gives dose per fraction, as in PortPy. Thresholds lambda are TOTAL doses in Gy and are
divided by the number of fractions inside h, so all penalties are in per-fraction dose.
"""
import json
import os

import numpy as np
import scipy.sparse as sp

PRESCRIPTION = 60.0  # Gy, total
RIDGE = 1e-6         # epsilon in (epsilon/2)||x||^2; PLACEHOLDER, to be chosen

WEIGHT = 1e5         # weight of all 16 threshold penalties = PortPy's tumor-underdose weight

# (kind, structure, low, high) in total Gy. Goal-to-limit range where the protocol has a goal;
# limit +/- 10% otherwise.
THRESHOLDS = (
    [("max", "PTV", 66.0, 69.0), ("max", "CORD", 48.0, 50.0),
     ("mean", "ESOPHAGUS", 21.0, 34.0), ("mean", "HEART", 20.0, 27.0),
     ("mean", "LUNGS_NOT_GTV", 20.0, 21.0)]
    + [("max", s, 0.9 * 66, 1.1 * 66) for s in
       ("ESOPHAGUS", "HEART", "LUNG_L", "LUNG_R", "LUNGS_NOT_GTV")]
    + [("max", "SKIN", 0.9 * 60, 1.1 * 60)]
    + [("max", f"RIND_{i}", 0.9 * f * 60, 1.1 * f * 60)
       for i, f in enumerate((1.1, 1.05, 0.9, 0.85, 0.75))]
)
NAMES = [f"{k}_{s}" for k, s, _, _ in THRESHOLDS]
LOW = np.array([t[2] for t in THRESHOLDS])
HIGH = np.array([t[3] for t in THRESHOLDS])


class Instance:
    def __init__(self, path):
        self.meta = json.load(open(os.path.join(path, "meta.json")))
        D = sp.load_npz(os.path.join(path, "D.npz")).tocsr()
        z = np.load(os.path.join(path, "structures.npz"))
        self.nf = self.meta["num_fractions"]
        self.p = PRESCRIPTION / self.nf
        objs = self.meta["opt_params"]["objective_functions"]
        self.organ = {o["structure_name"]: o["weight"] for o in objs if o["type"] == "quadratic"}
        self.w_over = next(o["weight"] for o in objs if o["type"] == "quadratic-overdose")
        self.w_under = next(o["weight"] for o in objs if o["type"] == "quadratic-underdose")
        w_sm = next(o["weight"] for o in objs if o["type"] == "smoothness-quadratic")
        names = sorted(set(self.organ) | {"PTV"} | {t[1] for t in THRESHOLDS})
        # Keep only voxels that appear in some term, and renumber them.
        keep = np.unique(np.concatenate([z["idx_" + s] for s in names]))
        self.D = D[keep]
        self.DT = self.D.T.tocsr()
        self.idx = {s: np.searchsorted(keep, z["idx_" + s]) for s in names}
        self.m, self.n = self.D.shape
        # Mean dose over the whole structure; the part outside the dose grid counts as zero dose.
        self.mean_row = {}
        for k, s, _, _ in THRESHOLDS:
            if k == "mean":
                v = z["vol_" + s]
                self.mean_row[s] = v / v.sum() * self.meta["structures"][s]["fraction_in_grid"]
        # One diagonal weight per voxel for all organ-at-risk quadratics.
        self.voxel_w = np.zeros(self.m)
        for s, w in self.organ.items():
            self.voxel_w[self.idx[s]] += w / len(self.idx[s])
        Qx = sp.load_npz(os.path.join(path, "Qx.npz"))
        Qy = sp.load_npz(os.path.join(path, "Qy.npz"))
        self.Q = sp.vstack([np.sqrt(w_sm * 0.6 / self.meta["num_cols"]) * Qx,
                            np.sqrt(w_sm * 0.4 / self.meta["num_rows"]) * Qy]).tocsr()
        self.Q = self.Q[np.diff(self.Q.indptr) > 0]   # drop empty rows

    def excess(self, x, lam):
        """For each threshold: total-dose excess over lambda, one array per threshold."""
        y = self.D @ x
        out = []
        for (k, s, _, _), l in zip(THRESHOLDS, lam):
            d = y[self.idx[s]]
            a = d if k == "max" else np.atleast_1d(self.mean_row[s] @ d)
            out.append(self.nf * a - l)
        return out

    def h(self, x, lam, w=None, grad=False):
        """Objective h(x, lambda). w: one weight per threshold (default: WEIGHT for all)."""
        w = np.full(len(THRESHOLDS), WEIGHT) if w is None else w
        y = self.D @ x
        iP = self.idx["PTV"]
        yP, nP = y[iP], len(iP)
        over, under = np.maximum(yP - self.p, 0), np.maximum(self.p - yP, 0)
        Qx = self.Q @ x
        val = (self.voxel_w @ y**2 + self.w_over / nP * over @ over
               + self.w_under / nP * under @ under + Qx @ Qx + RIDGE / 2 * x @ x)
        g = 2 * self.voxel_w * y
        g[iP] += 2 / nP * (self.w_over * over - self.w_under * under)
        for (k, s, _, _), l, ws in zip(THRESHOLDS, np.asarray(lam) / self.nf, w):
            i = self.idx[s]
            if k == "max":
                e = np.maximum(y[i] - l, 0)
                val += ws / len(i) * e @ e
                g[i] += 2 * ws / len(i) * e
            else:
                a = self.mean_row[s]
                e = max(a @ y[i] - l, 0)
                val += ws * e**2
                g[i] += 2 * ws * e * a
        if not grad:
            return val
        return val, self.DT @ g + 2 * (self.Q.T @ Qx) + RIDGE * x


def draw_lambdas(n, seed):
    """n independent draws from P_lambda: uniform on each threshold's range."""
    return np.random.default_rng(seed).uniform(LOW, HIGH, size=(n, len(LOW)))
