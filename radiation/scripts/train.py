"""Train one proxy by projected SGD and record its loss on the validation and test draws along the way.
Writes results/training/<name of the run>.npz.

  python -m scripts.train gradient_q5 --sharpness 3 --step 16              # learned prototypes
  python -m scripts.train gradient_q5 --sharpness 3 --gamma 0.1 --step 16  # with the penalty
  python -m scripts.train gradient_q5 --sharpness 3 --start plugin --steps 0   # plug-in prototypes, no training

Saved: losses per draw at each checkpoint (val, test: checkpoints x draws), the penalty at each checkpoint,
the batch loss before every step without and with the penalty (train), and the final prototypes (B).
With these, any of the four curves (training or test loss, without or with the penalty) can be plotted
against steps or against sample gradients (steps x batch). Also saved: where the run was computed.
"""
import argparse
import os
import time

import numpy as np
import torch

from radproxy.objective import TEST_SEED, VALIDATION_SEED, RadiationObjective, draw_lambdas
from radproxy.provenance import provenance
from radproxy.training import curvature_bound, losses, make_proxy, penalty, sgd


def run_name(centers, sharpness, gamma, step, start, center, steps, batch, run):
    return f"{centers}_{start}_sharp{sharpness:g}_gamma{gamma:g}_step{step:g}_{center}_T{steps}_b{batch}_run{run}"


def train(obj, L, centers, sharpness, gamma=0.0, step=1.0, start="zero", center="zero", steps=5000, batch=8,
          run=0, num_checkpoints=100, validation_size=200, test_size=200):
    """step is the multiplier of 1 / (L + gamma). center: the penalty pulls the prototypes toward "zero"
    or toward the best "static" plan."""
    proxy = make_proxy(obj, centers, sharpness, start)
    c = torch.from_numpy(np.load("results/best_static_plan.npy"))[:, None] if center == "static" else 0.0
    sets = {"val": torch.from_numpy(draw_lambdas(validation_size, VALIDATION_SEED)),
            "test": torch.from_numpy(draw_lambdas(test_size, TEST_SEED))}
    # Half of the checkpoints are spaced geometrically (for the fast early progress and log axes), half evenly.
    checkpoints = sorted({0, steps} | set(np.geomspace(1, max(steps, 1), num_checkpoints // 2).round().astype(int))
                         | set(np.linspace(0, steps, num_checkpoints // 2 + 1).round().astype(int)))
    checkpoints = [s for s in checkpoints if s <= steps]
    record = {"val": [], "test": [], "penalty": [], "seconds": []}
    start_time = time.time()

    def at_checkpoint(step_number):
        for name, lam in sets.items():
            record[name].append(losses(obj, proxy, lam))
        record["penalty"].append(penalty(proxy, gamma, c).item())
        record["seconds"].append(time.time() - start_time)

    history = sgd(obj, proxy, gamma, step / (L + gamma), steps, batch, run, c, checkpoints, at_checkpoint)
    done = len(record["val"])   # fewer than len(checkpoints) if the run diverged
    os.makedirs("results/training", exist_ok=True)
    name = run_name(centers, sharpness, gamma, step, start, center, steps, batch, run)
    np.savez(f"results/training/{name}.npz", centers=centers, sharpness=sharpness, gamma=gamma, step=step,
             start=start, center=center, steps=steps, batch=batch, run=run, L=L,
             checkpoints=checkpoints[:done], diverged=len(history) < steps, train=history,
             B=proxy.B.detach().numpy(), **{k: np.array(v) for k, v in record.items()}, **provenance())
    print(f"{name}: validation loss {record['val'][-1].mean():.2f}, test loss {record['test'][-1].mean():.2f}"
          f"{' (DIVERGED)' if len(history) < steps else ''}, {time.time() - start_time:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("centers", help="name of a file in results/centers, e.g. gradient_q5")
    ap.add_argument("--sharpness", type=float, required=True)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--step", type=float, default=1.0, help="multiplier of 1 / (L + gamma); above 1 is outside the theory")
    ap.add_argument("--start", choices=["zero", "static", "plugin"], default="zero")
    ap.add_argument("--center", choices=["zero", "static"], default="zero")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--run", type=int, default=0, help="number of the run; sets the training draws")
    ap.add_argument("--data", default="data")
    args = vars(ap.parse_args())
    obj = RadiationObjective(args.pop("data"))
    train(obj, curvature_bound(obj), **args)
