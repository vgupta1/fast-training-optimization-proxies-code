"""Grouping runs into methods and choosing tuning parameters, on made-up runs. Run from radiation/:  python -m pytest"""
from itertools import product

import numpy as np

from radproxy.summary import (SETTINGS, at_edge, best_on_validation, late_change, loss_statistics, method_of,
                              other_seeds, paired_difference, tail_statistics, tuning_groups)
from scripts.experiment_plugin_vs_learned import SEEDS, TUNED, stage_2


def fake_run(val, test=0.0, diverged=False, **settings):
    """A run with constant validation and test losses."""
    run = dict(centers="q5", sharpness=1.0, gamma=0.0, step=1.0, start="zero", center="zero", steps=5000, batch=8, run=0)
    return {**run, **settings, "diverged": diverged, "val": np.full((3, 4), float(val)), "test": np.full((3, 4), float(test))}


def grid():
    """Two architectures x two gammas x (two sharpness x two steps), and plug-in runs with two sharpness
    values. Validation loss = sharpness + step + gamma, plus 1 for q10 and 5 for plug-in, so the best run of
    a group is known; the test loss is highest exactly where the validation loss is lowest."""
    runs = [fake_run(val=s + e + g + (c == "q10"), test=-(s + e + g), centers=c, gamma=g, sharpness=s, step=e)
            for c, g, s, e in product(["q5", "q10"], [0.0, 0.1], [1.0, 3.0], [2.0, 4.0])]
    runs += [fake_run(val=5 + s, centers=c, sharpness=s, start="plugin", steps=0) for c, s in product(["q5", "q10"], [1.0, 3.0])]
    return runs


def test_groups():
    """A group holds exactly the tuning runs that differ only in the tuned settings."""
    runs = grid()
    extras = [fake_run(val=0, batch=32), fake_run(val=0, steps=100), fake_run(val=0, center="static"),
              fake_run(val=0, start="static")]
    seeds = [fake_run(val=-1, sharpness=1.0, step=2.0, run=3)]   # another training seed: never a tuning run
    groups = tuning_groups(runs + extras + seeds, TUNED)
    assert len(groups) == 4 + 2 + len(extras)   # learned (2 architectures x 2 gammas), plug-in, one per extra
    for method, group in groups.items():
        assert all(r["run"] == 0 for r in group)
        assert all(method_of(r, TUNED) == method for r in group)
        tuned_values = [(r["sharpness"], r["step"]) for r in group]
        assert len(set(tuned_values)) == len(group)   # each (sharpness, step) once
    sizes = sorted(len(g) for g in groups.values())
    assert sizes == [1] * len(extras) + [2, 2] + [4] * 4
    # Tuning gamma as well merges the two gammas of each architecture; plug-in groups do not change.
    merged = tuning_groups(runs, TUNED + ("gamma",))
    assert sorted(len(g) for g in merged.values()) == [2, 2, 8, 8]


def test_selection():
    """The chosen run has the lowest validation loss within its own group. Runs of other groups, diverged
    runs and test losses play no part."""
    runs = grid()
    for method, group in tuning_groups(runs, TUNED).items():
        chosen = best_on_validation(group)
        assert (chosen["sharpness"], chosen["step"]) == ((1.0, 2.0) if chosen["steps"] > 0 else (1.0, 1.0))
        assert dict(method)["gamma"] == chosen["gamma"] and dict(method)["centers"] == chosen["centers"]
    for group in tuning_groups(runs, TUNED + ("gamma",)).values():
        assert best_on_validation(group)["gamma"] == 0.0
    # A diverged run is never chosen, even with the lowest validation loss.
    group = [fake_run(val=1, step=2.0), fake_run(val=0, step=8.0, diverged=True)]
    assert best_on_validation(group)["step"] == 2.0
    assert best_on_validation([fake_run(val=0, diverged=True)]) is None
    # Selection does not read test losses: unreadable ones change nothing.
    for r in runs:
        r["test"] = None
    assert all(best_on_validation(g)["sharpness"] == 1.0 for g in tuning_groups(runs, TUNED).values())


def test_stage_2():
    """Stage 2 reruns the chosen run of every learned method, and only those, with the new training seeds."""
    runs = grid()
    configs = stage_2(runs)
    assert len(configs) == 4 * len(SEEDS) and all(c["run"] != 0 and c["steps"] > 0 for c in configs)
    assert {(c["centers"], c["gamma"], c["sharpness"], c["step"]) for c in configs} == \
        {(c, g, 1.0, 2.0) for c, g in product(["q5", "q10"], [0.0, 0.1])}
    assert all(set(c) == set(SETTINGS) for c in configs)
    # other_seeds finds the reruns of one chosen run and nothing else.
    reruns = [fake_run(val=0, **c) for c in configs]
    chosen = best_on_validation(tuning_groups(runs, TUNED)[method_of(reruns[0], TUNED)])
    found = other_seeds(runs + reruns, chosen)
    assert sorted(r["run"] for r in found) == list(SEEDS)
    assert all(method_of(r, ()) == method_of(chosen, ()) for r in found)


def test_edges_and_statistics():
    group = [fake_run(val=v, sharpness=s, step=e, gamma=g) for v, s, e, g in [(1, 1, 2, 0), (2, 3, 4, 0), (3, 10, 8, 1)]]
    tuned = TUNED + ("gamma",)
    assert at_edge(group[0], group, tuned) == ["sharpness", "step"]   # smallest values; gamma = 0 is not an edge
    assert at_edge(group[1], group, tuned) == []
    assert at_edge(group[2], group, tuned) == ["sharpness", "step", "gamma"]
    h_star, h_static, test = np.array([10.0, 20.0, 30.0]), np.array([14.0, 30.0, 34.0]), np.array([11.0, 25.0, 30.0])
    stats = loss_statistics(test, h_star, h_static)
    assert np.isclose(stats["rel_subopt"], 100 * 2 / 20) and np.isclose(stats["share"], 100 * 4 / 6)
    assert stats["median_subopt"] == 1.0 and stats["worst_subopt"] == 5.0 and np.isclose(stats["test_loss"], 22.0)
    # 100 draws with suboptimality 1, 2, ..., 100: the worst 5% are 96 to 100.
    tail = tail_statistics(np.random.default_rng(0).permutation(np.arange(1.0, 101.0)))
    assert np.isclose(tail["worst_5_mean"], 98.0) and tail["worst_subopt"] == 100.0 and np.isclose(tail["p95"], 95.05)
    mean, se = paired_difference(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]))
    assert np.isclose(mean, 1.0) and np.isclose(se, 1 / 3 ** 0.5)
    # Validation loss 20, 12, 10 at steps 0, 50, 100: at step 80 it is 10.8 by interpolation, 8% above the end.
    run = {"val": np.array([[20.0], [12.0], [10.0]]), "checkpoints": np.array([0, 50, 100])}
    assert np.isclose(late_change(run), 8.0)
