"""Run from radiation/:  python -m pytest"""
import json

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from radproxy.exact_solver import build_problem
from radproxy.objective import HIGH, LOW, RadiationObjective, draw_lambdas
from radproxy.proxy import load_probe_plans


@pytest.fixture(scope="module")
def obj():
    return RadiationObjective("data")


def test_known_values(obj):
    """Optimal values found by the exact solver (Clarabel, 12/18/2026)."""
    lam = torch.from_numpy(np.stack([LOW, (LOW + HIGH) / 2, HIGH]))
    assert obj.loss(load_probe_plans(), lam).numpy() == pytest.approx([144.655, 87.225, 86.064], abs=2e-3)


def test_all_thresholds_active(obj):
    """Every beamlet at 1.5 exceeds all 16 thresholds. Value confirmed 12/19/2026 by the CVXPY model and by
    a separate calculation from the data files."""
    x = torch.full((obj.n, 1), 1.5, dtype=torch.float64)
    lam = torch.from_numpy((LOW + HIGH) / 2)[None, :]
    assert (obj.max_excess(x, lam) > 0).all()
    assert obj.loss(x, lam).item() == pytest.approx(34347895.07778, rel=1e-9)


def test_gradient(obj):
    """Autograd matches finite differences along a random direction, at a plan where penalties are active."""
    rng = np.random.default_rng(0)
    x = torch.tensor(1.2 * np.load("data/probe_plans.npy")[:, [1]], requires_grad=True)
    v = torch.from_numpy(rng.standard_normal((obj.n, 1)))
    lam = torch.from_numpy(draw_lambdas(1, seed=0))
    obj.loss(x, lam).sum().backward()
    with torch.no_grad():
        fd = (obj.loss(x + 1e-6 * v, lam) - obj.loss(x - 1e-6 * v, lam)).item() / 2e-6
    assert (x.grad * v).sum().item() == pytest.approx(fd, rel=1e-5)


def test_exact_solver(tmp_path):
    """On a small random piece of the data: the solver's optimal value is our h, with zero projected gradient."""
    rng = np.random.default_rng(1)
    z = np.load("data/structures.npz")
    D = sp.load_npz("data/D.npz").tocsr()
    columns = np.sort(rng.choice(D.shape[1], 100, replace=False))
    D = 50 * D[:, columns]   # rescaled so that few beamlets can still deliver the dose
    small = {}
    for key in z.files:
        if key.startswith("idx_"):
            s = key[4:]
            best = np.sort(np.argsort(-np.asarray(D[z[key]].sum(1)).ravel())[:40])   # highest-dose voxels
            small[key], small["vol_" + s] = z[key][best], z["vol_" + s][best]
    np.savez(tmp_path / "structures.npz", **small)
    sp.save_npz(tmp_path / "D.npz", D)
    for q in ("Qx", "Qy"):
        sp.save_npz(tmp_path / f"{q}.npz", sp.load_npz(f"data/{q}.npz").tocsr()[:, columns])
    json.dump(json.load(open("data/meta.json")), open(tmp_path / "meta.json", "w"))

    obj = RadiationObjective(tmp_path)
    problem, x, lam = build_problem(obj)
    for l in draw_lambdas(2, seed=0):
        lam.value = l
        problem.solve(solver="CLARABEL")
        plan = torch.tensor(np.maximum(x.value, 0)[:, None], requires_grad=True)
        h = obj.loss(plan, torch.from_numpy(l[None, :])).sum()
        h.backward()
        assert h.item() == pytest.approx(problem.value, rel=1e-6)
        assert (plan - torch.relu(plan - plan.grad)).norm().item() < 1e-2
        assert (obj.max_excess(plan.detach(), torch.from_numpy(l[None, :])) > 0).any()   # something binds
