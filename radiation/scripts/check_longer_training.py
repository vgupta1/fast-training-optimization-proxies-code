"""A check before rerunning experiment 1. In its first run (12/30/2026), training from zero for 5,000 steps
had not converged, and at q = 20 the learned prototypes were worse than plug-in. Two possible remedies, at
q = 20 and the two sharpness values that matter (1, selected for learned; 3, selected for plug-in):

  LONGER       20,000 steps from zero, no penalty, at step multipliers 4 and 6
  FROM_STATIC  5,000 steps starting at the best static plan, with the penalty pulling toward it, for four
               values of gamma (0 shows the effect of the start alone)

12 runs. Writes results/training/, like the experiments.

  python -m scripts.check_longer_training --list
  python -m scripts.check_longer_training --task 3 --num-tasks 12   # run 3 only
  python -m scripts.check_longer_training --table                   # the runs so far, next to their references

The table's references are runs of experiment 1 (scripts.experiment_plugin_vs_learned): plug-in, and
5,000 steps from zero at step multiplier 4. Columns: validation loss after 5,000, 10,000 and 20,000 steps
(interpolated between checkpoints), then the statistics of the final prototypes on the test draws.
"""
import argparse
import os
from itertools import product

import numpy as np

from radproxy.objective import RadiationObjective
from radproxy.summary import load_runs, loss_statistics, references_at_test_draws
from radproxy.training import run_path
from scripts.train import train

Q20 = "gradient_q20"
LONGER = [dict(centers=Q20, sharpness=s, step=e, steps=20000) for s, e in product([1, 3], [4, 6])]
FROM_STATIC = [dict(centers=Q20, sharpness=s, gamma=g, step=4, start="static", center="static")
               for s, g in product([1, 3], [0, 0.01, 0.1, 1])]
CHECK = LONGER + FROM_STATIC
REFERENCES = ([dict(centers=Q20, sharpness=s, start="plugin", steps=0) for s in [1, 3]]
              + [dict(centers=Q20, sharpness=s, step=4) for s in [1, 3]])


def print_table(runs, h_star, h_static):
    print(f"{'start':>7s} {'center':>7s} {'sharp':>5s} {'gamma':>6s} {'step':>4s} {'steps':>6s} {'diverged':>8s} "
          f"{'val 5k':>8s} {'val 10k':>8s} {'val 20k':>8s} {'test loss':>9s} {'share %':>7s} {'median':>7s} {'worst':>7s}")
    for r in runs:
        validation, steps = r["val"].mean(1), r["checkpoints"]
        at = [f"{np.interp(t, steps, validation):8.2f}" if t <= steps[-1] else " " * 8 for t in (5000, 10000, 20000)]
        if r["steps"] == 0:
            at[0] = f"{validation[-1]:8.2f}"   # plug-in: no training
        s = loss_statistics(r["test"][-1], h_star, h_static)
        print(f"{r['start']:>7s} {r['center']:>7s} {r['sharpness']:>5g} {r['gamma']:>6g} {r['step']:>4g} {r['steps']:>6d} "
              f"{str(r['diverged']):>8s} {' '.join(at)} {s['test_loss']:>9.2f} {s['share']:>7.1f} "
              f"{s['median_subopt']:>7.2f} {s['worst_subopt']:>7.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--skip-existing", action="store_true",
                    help="Reuse saved runs. Only safe if the code and the distribution of lambda have not changed.")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    if args.list:
        for i, config in enumerate(CHECK):
            print(i, config)
        raise SystemExit
    obj = RadiationObjective(args.data)
    if args.table:
        runs = load_runs(REFERENCES + CHECK, partial=True)
        print(f"{len(runs)} of {len(REFERENCES + CHECK)} runs (4 references, then the 12 of the check)")
        print_table(runs, *references_at_test_draws(obj))
        raise SystemExit
    for config in CHECK[args.task::args.num_tasks]:
        if args.skip_existing and os.path.exists(run_path(config)):
            continue
        train(obj, config)
