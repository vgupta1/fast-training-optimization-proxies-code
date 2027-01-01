"""Run from radiation/:  python -m pytest"""
import numpy as np
import torch

from radproxy.objective import LARGE_TEST_SIZE, TEST_SIZE, RadiationObjective
from radproxy.lbfgs import load_exact
from scripts.solve_exact import set_lambdas, set_names


def test_saved_exact_solves():
    """results/exact_solves.npz has a solve at every lambda that the experiments use: the test draws and
    the plug-in lambdas of every centers file. The saved optimal values are h at the saved plans."""
    obj = RadiationObjective()
    assert len(set_names()) == 16
    for name in set_names():
        saved = load_exact(name)
        assert np.array_equal(saved["lam"], set_lambdas(name)), name
        x, lam = torch.from_numpy(saved["x"][:2]).T, torch.from_numpy(saved["lam"][:2])
        assert (x >= 0).all() and np.allclose(obj.loss(x, lam).numpy(), saved["h"][:2], rtol=1e-9), name


def test_large_test_set():
    """The large test set is the test draws followed by the draws of the set "large_test"."""
    assert len(set_lambdas("large_test")) == LARGE_TEST_SIZE - TEST_SIZE
    assert not (set_lambdas("large_test")[:, None, :] == set_lambdas("test")[None]).all(2).any()
