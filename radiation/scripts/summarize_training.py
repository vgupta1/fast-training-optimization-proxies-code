"""The table of experiment 1: plug-in against learned prototypes on the test draws.
Prints it and writes results/plugin_vs_learned_stage<1 or 2>.csv.

  python -m scripts.summarize_training              # after stage 2: learned rows average 10 training seeds
  python -m scripts.summarize_training --stage 1    # after stage 1: every row is its tuning run (one seed)
  python -m scripts.summarize_training --stage 1 --partial   # the runs so far; prints only

Reads exactly the runs of scripts.experiment_plugin_vs_learned and stops if one is missing (unless
--partial). Sharpness and step size are chosen on the validation draws, for every q and gamma; the rows
"gamma tuned" also choose gamma there. Test losses are used only for the reported numbers. Columns:

  edge          tuned settings whose chosen value is at the end of its grid: extend the grid there
  late %        percent by which the validation loss still fell over the last fifth of the tuning run
  seeds, unst.  training seeds behind the row, and how many of them diverged. Diverged seeds are included
                in every statistic of the row, so they show up as a large sd
  test loss     mean over the test draws, averaged over seeds; sd: its standard deviation across seeds
  rel subopt %  mean suboptimality / mean optimal value
  share %       share of the value of knowing lambda that the proxy captures
  median, worst suboptimality (loss - optimal value) over the test draws
  Each statistic from "test loss" to "worst" is computed for every seed and then averaged over the seeds.
  So with 10 seeds "worst" is the average of each seed's worst draw, not the worst draw of any seed.
  vs plug-in    loss minus the loss of the plug-in proxy with the same centers, paired draw by draw
                (negative: learned is better), and its standard error across draws
"""
import argparse
import csv

import numpy as np
import torch

from radproxy.lbfgs import load_exact
from radproxy.objective import TEST_SEED, TEST_SIZE, RadiationObjective, draw_lambdas
from radproxy.summary import (at_edge, best_on_validation, late_change, load_runs, other_seeds, paired_difference,
                              loss_statistics, tuning_groups)
from scripts.experiment_plugin_vs_learned import STAGE_1, TUNED, stage_2


def table(stage_1_runs, stage_2_runs, h_star, h_static):
    """One row (a dictionary) per method, first with gamma fixed, then with gamma tuned. With no stage 2
    runs at all, a row reports its tuning run; a learned method whose stage 2 runs are missing (--partial)
    gets seeds = 0 and no test statistics."""
    plugin = {r["centers"]: r for r in map(best_on_validation, tuning_groups(stage_1_runs, TUNED).values())
              if r is not None and r["steps"] == 0}
    rows = []
    for tuned in (TUNED, TUNED + ("gamma",)):
        for group in tuning_groups(stage_1_runs, tuned).values():
            learned = group[0]["steps"] > 0
            if "gamma" in tuned and not learned:
                continue   # plug-in rows are already in the table
            row = dict(centers=group[0]["centers"],
                       prototypes=f"learned from {group[0]['start']}, toward {group[0]['center']}" if learned else "plug-in",
                       gamma_tuned="gamma" in tuned)
            chosen = best_on_validation(group)
            if chosen is None:
                rows.append({**row, "edge": "no stable run"})
                continue
            reported = other_seeds(stage_2_runs, chosen) if learned and stage_2_runs else [chosen]
            row.update(gamma=chosen["gamma"], sharpness=chosen["sharpness"], step=chosen["step"],
                       edge=" ".join(at_edge(chosen, group, tuned)), val_loss=chosen["val"][-1].mean(),
                       late_change=late_change(chosen) if learned else np.nan, seeds=len(reported))
            if not reported:
                rows.append(row)
                continue
            stats = [loss_statistics(r["test"][-1], h_star, h_static) for r in reported]
            row.update(diverged_seeds=sum(r["diverged"] for r in reported),
                       **{k: np.mean([s[k] for s in stats]) for k in stats[0]},
                       test_loss_sd=np.std([s["test_loss"] for s in stats], ddof=1) if len(stats) > 1 else np.nan)
            if learned and row["centers"] in plugin:
                seed_average = np.mean([r["test"][-1] for r in reported], axis=0)
                row["vs_plugin"], row["vs_plugin_se"] = paired_difference(seed_average, plugin[row["centers"]]["test"][-1])
            rows.append(row)
    return rows


COLUMNS = [("centers", "{:>13s}"), ("prototypes", "{:>32s}"), ("gamma", "{:>6g}"), ("sharpness", "{:>5g}"),
           ("step", "{:>4g}"), ("edge", "{:>20s}"), ("val_loss", "{:>8.2f}"), ("late_change", "{:>6.1f}"),
           ("seeds", "{:>5d}"), ("diverged_seeds", "{:>5d}"), ("test_loss", "{:>9.2f}"), ("test_loss_sd", "{:>6.2f}"),
           ("rel_subopt", "{:>12.1f}"), ("share", "{:>7.1f}"), ("median_subopt", "{:>7.2f}"),
           ("worst_subopt", "{:>7.1f}"), ("vs_plugin", "{:>10.2f}"), ("vs_plugin_se", "{:>6.2f}")]
HEADER = ["centers", "prototypes", "gamma", "sharp", "step", "edge", "val loss", "late %", "seeds", "unst.",
          "test loss", "sd", "rel subopt %", "share %", "median", "worst", "vs plug-in", "se"]


def print_table(rows):
    widths = [len(fmt.format("") if "s" in fmt else fmt.format(0)) for _, fmt in COLUMNS]
    for gamma_tuned, title in ((False, "gamma fixed"), (True, "gamma tuned on the validation draws")):
        print(f"\n{title}\n" + " ".join(f"{h:>{w}s}" for h, w in zip(HEADER, widths)))
        for row in rows:
            if row["gamma_tuned"] == gamma_tuned:
                print(" ".join(fmt.format(row[k]) if k in row and row[k] == row[k] else " " * w
                               for (k, fmt), w in zip(COLUMNS, widths)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2)
    ap.add_argument("--partial", action="store_true",
                    help="summarize the runs so far instead of stopping at a missing one; writes no file")
    args = ap.parse_args()

    stage_1_runs = load_runs(STAGE_1, args.partial)
    stage_2_runs = load_runs(stage_2(stage_1_runs), args.partial) if args.stage == 2 else []
    h_star = load_exact("test")["h"][:TEST_SIZE]
    obj = RadiationObjective()
    static = torch.from_numpy(np.load("results/best_static_plan.npy"))[:, None]
    lam = torch.from_numpy(draw_lambdas(TEST_SIZE, TEST_SEED))
    with torch.no_grad():
        h_static = torch.cat([obj.loss(static.expand(-1, len(l)), l) for l in lam.split(50)]).numpy()

    print(f"{len(stage_1_runs)} of {len(STAGE_1)} runs of stage 1, {len(stage_2_runs)} runs of stage 2, "
          f"{TEST_SIZE} test draws. Best static plan: test loss {h_static.mean():.2f}; optimal value {h_star.mean():.2f}")
    rows = table(stage_1_runs, stage_2_runs, h_star, h_static)
    print_table(rows)
    if not args.partial:
        csv_file = f"results/plugin_vs_learned_stage{args.stage}.csv"
        with open(csv_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["gamma_tuned"] + [k for k, _ in COLUMNS])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {csv_file}")
