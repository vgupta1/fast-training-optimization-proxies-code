"""Train one proxy by projected SGD and record its loss on the validation and test draws along the way.
Writes results/training/<name of the run>.npz.

  python -m scripts.train gradient_q5 --sharpness 3 --step 4               # learned prototypes
  python -m scripts.train gradient_q5 --sharpness 3 --gamma 0.1 --step 4   # with the penalty
  python -m scripts.train gradient_q5 --sharpness 3 --start plugin --steps 0   # plug-in prototypes, no training

Saved: losses per draw at each checkpoint (val, test: checkpoints x draws), the penalty and the seconds of
training at each checkpoint, the batch loss before every step without and with the penalty (train), and the
final prototypes (B). With these, any of the four curves (training or test loss, without or with the penalty)
can be plotted against steps or against sample gradients (steps x batch). Also saved: the settings, L, C,
the step size, and where the run was computed.
"""
import argparse
import os
import time

import numpy as np
import torch

from radproxy.objective import (TEST_SEED, TEST_SIZE, VALIDATION_SEED, VALIDATION_SIZE, RadiationObjective,
                                draw_lambdas)
from radproxy.provenance import provenance
from radproxy.training import (CURVATURE_FILE, DEFAULTS, losses, make_proxy, mixing_constant, penalty, run_path, sgd,
                               unstable)

NUM_CHECKPOINTS = 100
# A run stops when its validation objective exceeds STOP_FACTOR times its lowest value so far. In short runs
# from zero on 12/29/2026 (two architectures), it never exceeded 1.3 times at a stable step size (multiplier
# 6) and reached 3.3 to 28 times within 300 steps at unstable ones (multipliers 8 and 11). Stopping only
# saves time: an unstable run that is not stopped loses the selection on the validation draws anyway.
STOP_FACTOR = 4


def checkpoint_steps(steps, count):
    """About `count` steps at which to evaluate the proxy: half of them spaced geometrically (for the fast
    early progress and for log axes), half evenly. Always includes step 0 and the last step."""
    geometric = np.geomspace(1, max(steps, 1), count // 2).round().astype(int)
    even = np.linspace(0, steps, count // 2 + 1).round().astype(int)
    return sorted({0, steps} | {int(s) for s in geometric if s <= steps} | {int(s) for s in even})


def train(obj, config):
    """Run one configuration and save it. config is a dictionary with centers, sharpness, and any of the
    settings in radproxy.training.DEFAULTS:
      step    multiplier of 1 / (C L + gamma); above 1 is outside our theorems
      start   where the prototypes start: "zero", "static" or "plugin"
      center  the penalty pulls the prototypes toward "zero" or toward the best "static" plan
      run     number of the run; sets the training draws
    """
    c = {**DEFAULTS, **config}
    proxy = make_proxy(obj, c["centers"], c["sharpness"], c["start"])
    L = float(np.load(CURVATURE_FILE))
    C = mixing_constant(proxy, torch.from_numpy(draw_lambdas(4000, seed=3)))
    step_size = c["step"] / (C * L + c["gamma"])
    center = torch.from_numpy(np.load("results/best_static_plan.npy"))[:, None] if c["center"] == "static" else 0.0
    sets = {"val": torch.from_numpy(draw_lambdas(VALIDATION_SIZE, VALIDATION_SEED)),
            "test": torch.from_numpy(draw_lambdas(TEST_SIZE, TEST_SEED))}
    record = {"val": [], "test": [], "penalty": [], "seconds": []}
    start_time, evaluation_seconds, stopped = time.time(), 0.0, False

    def at_checkpoint(step_number):
        """Record the losses. Returns False, which stops the run, when the validation objective (loss plus
        penalty) exceeds STOP_FACTOR times its lowest value so far: with too large a step the loss does not
        become infinite; it oscillates far above the losses of a stable run and makes no progress."""
        nonlocal evaluation_seconds, stopped
        now = time.time()
        record["seconds"].append(now - start_time - evaluation_seconds)   # training only
        for name, lam in sets.items():
            record[name].append(losses(obj, proxy, lam))
        record["penalty"].append(penalty(proxy, c["gamma"], center).item())
        evaluation_seconds += time.time() - now
        stopped = unstable([v.mean() + p for v, p in zip(record["val"], record["penalty"])], STOP_FACTOR)
        return not stopped

    checkpoints = checkpoint_steps(c["steps"], NUM_CHECKPOINTS)
    history = sgd(obj, proxy, c["gamma"], step_size, c["steps"], c["batch"], c["run"], center, checkpoints, at_checkpoint)
    diverged = stopped or len(history) < c["steps"]   # stopped by the rule above, or the loss was not finite
    os.makedirs("results/training", exist_ok=True)
    np.savez(run_path(c), **c, L=L, C=C, step_size=step_size, checkpoints=checkpoints[:len(record["val"])],
             diverged=diverged, stop_factor=STOP_FACTOR, train=history, B=proxy.B.detach().numpy(),
             **{k: np.array(v) for k, v in record.items()}, **provenance())
    print(f"{os.path.basename(run_path(c))}: validation loss {record['val'][-1].mean():.2f}, "
          f"test loss {record['test'][-1].mean():.2f}{' (DIVERGED)' if diverged else ''}, "
          f"{record['seconds'][-1]:.0f}s of training, {evaluation_seconds:.0f}s of evaluation", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("centers", help="name of a file in results/centers, e.g. gradient_q5")
    ap.add_argument("--sharpness", type=float, required=True)
    ap.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    ap.add_argument("--step", type=float, default=DEFAULTS["step"], help="multiplier of 1 / (C L + gamma)")
    ap.add_argument("--start", choices=["zero", "static", "plugin"], default=DEFAULTS["start"])
    ap.add_argument("--center", choices=["zero", "static"], default=DEFAULTS["center"])
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    ap.add_argument("--run", type=int, default=DEFAULTS["run"], help="number of the run; sets the training draws")
    ap.add_argument("--data", default="data")
    config = vars(ap.parse_args())
    train(RadiationObjective(config.pop("data")), config)
