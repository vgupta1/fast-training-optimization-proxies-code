"""Step 7: the tails of experiment 1. Evaluates the final prototypes of experiment 1 on the large test set
(2,000 draws: the 200 test draws and 1,800 more), where 5% of the draws is 100 draws instead of 10. No
training. Prints a table and writes results/tails.csv and results/tails.npz (the loss of every proxy at
every draw).

  python -m scripts.evaluate_tails

Needs every run of experiment 1 (results/training) and results/large_test_values.npz.

Four proxies for each q. Plug-in and learned prototypes are each tuned on the validation draws (as in
scripts.summarize_training; gamma is tuned too), and they choose different sharpness values. A proxy with a
lower sharpness blends its prototypes more. To separate the effect of blending from the effect of learning,
each kind of prototype is also evaluated at the other's sharpness:

  plug-in, tuned                   the plug-in row of the table of experiment 1
  plug-in, learned's sharpness     the same prototypes, blended as the learned ones are
  learned, tuned                   the learned row of experiment 1: 10 training seeds
  learned, plug-in's sharpness     trained at plug-in's sharpness (step size tuned on the validation
                                   draws, same gamma); one training seed, the tuning run of stage 1

Columns (suboptimality = loss - optimal value, over the 2,000 draws):
  seeds         training runs behind the row
  loss          mean loss;  share %: share of the value of knowing lambda that the proxy captures
  mean, median, 90%, 95%, 99%    of the suboptimality
  worst 5%      mean suboptimality of the 100 worst draws
  worst         the worst draw
  Each statistic is computed for every seed and then averaged over the seeds, as in experiment 1.
  vs plug-in    loss minus the loss of "plug-in, tuned", paired draw by draw, and its standard error
"""
import csv

import numpy as np
import torch

from radproxy.lbfgs import LARGE_TEST_FILE
from radproxy.objective import LARGE_TEST_SIZE, TEST_SEED, TEST_SIZE, RadiationObjective, draw_lambdas
from radproxy.summary import (best_on_validation, load_runs, loss_statistics, method_of, other_seeds,
                              paired_difference, static_plan_losses, tail_statistics, tuning_groups)
from radproxy.training import losses, make_proxy, run_path
from scripts.experiment_plugin_vs_learned import STAGE_1, TUNED, stage_2


def proxies(stage_1_runs, stage_2_runs):
    """The rows of the table: (centers, prototypes, sharpness tuned?, the runs behind the row)."""
    tuned_gamma = TUNED + ("gamma",)
    chosen = [best_on_validation(group) for group in tuning_groups(stage_1_runs, tuned_gamma).values()]
    plugin = {r["centers"]: r for r in chosen if r["steps"] == 0}
    learned = {r["centers"]: r for r in chosen if r["steps"] > 0}
    rows = []
    for centers, p in plugin.items():
        l = learned[centers]
        rows.append((centers, "plug-in", True, [p]))
        rows.append((centers, "learned", True, other_seeds(stage_2_runs, l)))
        if p["sharpness"] != l["sharpness"]:
            # The same method as the chosen run, with the sharpness of the other kind of prototype.
            at_other = {kind: [r for r in stage_1_runs if r["run"] == 0 and r["sharpness"] == other["sharpness"]
                               and method_of(r, TUNED) == method_of(own, TUNED)]
                        for kind, own, other in [("plug-in", p, l), ("learned", l, p)]}
            rows.append((centers, "plug-in", False, [best_on_validation(at_other["plug-in"])]))
            rows.append((centers, "learned", False, [best_on_validation(at_other["learned"])]))
    return rows


def losses_of_run(obj, run, lam):
    """The losses at each row of lam of the proxy of a saved run, with its final prototypes. Checks them
    against the run's saved losses on the test draws, which are the first rows of lam."""
    proxy = make_proxy(obj, run["centers"], run["sharpness"], run["start"])
    if run["steps"] > 0:
        with torch.no_grad():
            proxy.B.copy_(torch.from_numpy(np.load(run_path(run))["B"]))
    loss = losses(obj, proxy, torch.from_numpy(lam))
    assert np.allclose(loss[:TEST_SIZE], run["test"][-1], rtol=1e-6), run_path(run)
    return loss


COLUMNS = [("centers", "{:>13s}"), ("prototypes", "{:>9s}"), ("sharpness", "{:>5g}"), ("sharpness_tuned", "{:>5s}"),
           ("seeds", "{:>5d}"), ("test_loss", "{:>8.2f}"), ("share", "{:>7.1f}"), ("mean_subopt", "{:>6.2f}"),
           ("median_subopt", "{:>6.2f}"), ("p90", "{:>6.1f}"), ("p95", "{:>6.1f}"), ("p99", "{:>6.1f}"),
           ("worst_5_mean", "{:>8.1f}"), ("worst_subopt", "{:>6.1f}"), ("vs_plugin", "{:>10.2f}"), ("vs_plugin_se", "{:>5.2f}")]
HEADER = ["centers", "prototypes", "sharp", "tuned", "seeds", "loss", "share %", "mean", "median", "90%", "95%", "99%",
          "worst 5%", "worst", "vs plug-in", "se"]


if __name__ == "__main__":
    obj = RadiationObjective()
    lam = draw_lambdas(LARGE_TEST_SIZE, TEST_SEED)
    saved = np.load(LARGE_TEST_FILE)
    assert np.array_equal(saved["lam"], lam)
    h_star, h_static = saved["h"], static_plan_losses(obj, lam)
    stage_1_runs = load_runs(STAGE_1)
    stage_2_runs = load_runs(stage_2(stage_1_runs))

    table, per_draw = [], {}
    for centers, prototypes, tuned, runs in proxies(stage_1_runs, stage_2_runs):
        loss = np.array([losses_of_run(obj, run, lam) for run in runs])   # seeds x draws
        stats = [{**loss_statistics(l, h_star, h_static), **tail_statistics(l - h_star),
                  "mean_subopt": (l - h_star).mean()} for l in loss]
        row = dict(centers=centers, prototypes=prototypes, sharpness=runs[0]["sharpness"],
                   sharpness_tuned="yes" if tuned else "no", gamma=runs[0]["gamma"], step=runs[0]["step"],
                   seeds=len(runs), **{k: np.mean([s[k] for s in stats]) for k in stats[0]})
        if (prototypes, tuned) == ("plug-in", True):
            plugin_loss = loss[0]
        else:
            row["vs_plugin"], row["vs_plugin_se"] = paired_difference(loss.mean(0), plugin_loss)
        table.append(row)
        per_draw[f"{centers}_{prototypes}_sharp{row['sharpness']:g}"] = loss

    print(f"{LARGE_TEST_SIZE} draws. Optimal value: mean {h_star.mean():.2f}. Best static plan: mean loss "
          f"{h_static.mean():.2f}; suboptimality 95% {np.percentile(h_static - h_star, 95):.1f}, "
          f"worst 5% {tail_statistics(h_static - h_star)['worst_5_mean']:.1f}, worst {(h_static - h_star).max():.1f}\n")
    widths = [len(fmt.format("") if "s" in fmt else fmt.format(0)) for _, fmt in COLUMNS]
    print(" ".join(f"{h:>{w}s}" for h, w in zip(HEADER, widths)))
    for row in table:
        print(" ".join(fmt.format(row[k]) if k in row else " " * w for (k, fmt), w in zip(COLUMNS, widths)))

    with open("results/tails.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["gamma", "step"] + [k for k, _ in COLUMNS], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    np.savez_compressed("results/tails.npz", lam=lam, h_star=h_star, h_static=h_static, **per_draw)
    print("\nwrote results/tails.csv and results/tails.npz")
