"""Experiment 1: plug-in against learned prototypes, with the same centers and softmax weights
(k-means in the gradient embedding). The learned prototypes start at the best static plan, and the penalty
pulls them toward it. Two stages:

  Stage 1, tuning: 18 plug-in runs (no training) and 288 training runs over a grid of sharpness, penalty
  gamma and step size, each with one training seed (run 0).
  Stage 2, reporting: for each q and gamma, the sharpness and step size that stage 1 selects on the
  validation draws, rerun with 10 new training seeds: 120 runs. Needs every run of stage 1.

The first version of this experiment (12/30/2026, commit 2640a96) started the prototypes at zero, with the
penalty toward zero, gamma up to 10 and step multipliers up to 8. Training from zero had not converged
after 5,000 steps, or after 20,000 (scripts.check_longer_training); no gamma above 0.01 helped; and the
multiplier 8 was unstable in nearly every run.

  python -m scripts.experiment_plugin_vs_learned --list                      # print the runs of stage 1
  python -m scripts.experiment_plugin_vs_learned --task 3 --num-tasks 306    # run 3 of stage 1 only
  python -m scripts.experiment_plugin_vs_learned --task 3 --num-tasks 60     # runs 3, 63, 123, ...
  python -m scripts.experiment_plugin_vs_learned --plugin-only               # just the 18 plug-in runs (a few minutes)
  python -m scripts.experiment_plugin_vs_learned --stage 2 --task 3 --num-tasks 120

scripts.summarize_training makes the table.
"""
import argparse
import os
from itertools import product

from radproxy.objective import RadiationObjective
from radproxy.summary import SETTINGS, best_on_validation, load_runs, tuning_groups
from radproxy.training import run_path
from scripts.train import train

CENTERS = ["gradient_q5", "gradient_q10", "gradient_q20"]
SHARPNESS = [0.1, 0.3, 1, 3, 10, 30]
GAMMAS = [0, 1e-2, 1e-1, 1]
STEPS = [0.5, 1, 2, 4]      # multiples of the theory's step 1 / (C L + gamma)
SEEDS = range(1, 11)        # training seeds of stage 2; seed 0 is the tuning run
TUNED = ("sharpness", "step")

PLUGIN = [dict(centers=c, sharpness=s, start="plugin", steps=0) for c, s in product(CENTERS, SHARPNESS)]
LEARNED = [dict(centers=c, sharpness=s, gamma=g, step=e, start="static", center="static")
           for c, s, g, e in product(CENTERS, SHARPNESS, GAMMAS, STEPS)]
STAGE_1 = PLUGIN + LEARNED


def stage_2(stage_1_runs):
    """The configurations of stage 2: for every learned method (a q and a gamma), the run of stage 1 that
    is best on the validation draws, with each of the new training seeds."""
    chosen = [best_on_validation(group) for group in tuning_groups(stage_1_runs, TUNED).values()]
    return [{**{k: run[k] for k in SETTINGS}, "run": seed}
            for run in chosen if run is not None and run["steps"] > 0 for seed in SEEDS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--plugin-only", action="store_true")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Reuse saved runs. Only safe if the code and the distribution of lambda have not changed.")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    if args.plugin_only:
        configs = PLUGIN
    elif args.stage == 1:
        configs = STAGE_1
    else:
        configs = stage_2(load_runs(STAGE_1))
    if args.list:
        for i, config in enumerate(configs):
            print(i, config)
        raise SystemExit
    obj = RadiationObjective(args.data)
    for config in configs[args.task::args.num_tasks]:
        if args.skip_existing and os.path.exists(run_path(config)):
            continue
        train(obj, config)
