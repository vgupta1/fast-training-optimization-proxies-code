"""Experiment 1: plug-in against learned prototypes, with the same centers and softmax weights
(k-means in the gradient embedding), over a grid of sharpness, penalty gamma and step size.
18 plug-in runs (no training) and 540 training runs of about 20 minutes each on 2 cores.

  python -m scripts.experiment_plugin_vs_learned --list                      # print the grid
  python -m scripts.experiment_plugin_vs_learned --task 3 --num-tasks 60     # runs 3, 63, 123, ...
  python -m scripts.experiment_plugin_vs_learned --plugin-only               # just the 18 plug-in runs (a few minutes)

Sharpness and step size are tuned on the validation draws, separately for every q, every gamma, and for
plug-in and learned prototypes; scripts.summarize_training does the selection.
"""
import argparse
import os
from itertools import product

from radproxy.objective import RadiationObjective
from radproxy.training import curvature_bound
from scripts.train import run_name, train

CENTERS = ["gradient_q5", "gradient_q10", "gradient_q20"]
SHARPNESS = [0.1, 0.3, 1, 3, 10, 30]
GAMMAS = [0, 1e-3, 1e-2, 1e-1, 1, 10]
STEPS = [1, 4, 16, 64, 256]   # multiples of the theory's step 1 / (L + gamma); extend if 256 is the best

PLUGIN = [dict(centers=c, sharpness=s, start="plugin", steps=0) for c, s in product(CENTERS, SHARPNESS)]
LEARNED = [dict(centers=c, sharpness=s, gamma=g, step=e) for c, s, g, e in product(CENTERS, SHARPNESS, GAMMAS, STEPS)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--plugin-only", action="store_true")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Reuse saved runs. Only safe if the code and the distribution of lambda have not changed.")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    grid = PLUGIN if args.plugin_only else PLUGIN + LEARNED
    if args.list:
        for i, config in enumerate(grid):
            print(i, config)
        raise SystemExit
    obj = RadiationObjective(args.data)
    L = curvature_bound(obj)
    defaults = dict(gamma=0.0, step=1.0, start="zero", center="zero", steps=5000, batch=8, run=0)
    for config in grid[args.task::args.num_tasks]:
        if args.skip_existing and os.path.exists(f"results/training/{run_name(**{**defaults, **config})}.npz"):
            continue
        train(obj, L, **config)
