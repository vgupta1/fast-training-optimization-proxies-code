"""Reading the saved exact solves, and the record of where a result was computed.

results/exact_solves.npz (in the repo, written by scripts.pack_exact) holds every exact solve, one row each:
  set      "test" for the test draws, or the name of a file in results/centers for plug-in prototypes
  number   the position within the set: test draw 0, 1, ...; or the number of the center
  lam, x   the thresholds and the optimal plan
  h, gap   the optimal value and the certified optimality gap
  seconds, machine, cpu, threads    how long the solve took, and where it ran
"""
import os
import platform
import subprocess

import numpy as np
import scipy
import torch

EXACT_FILE = "results/exact_solves.npz"


def load_exact(set_name, file=EXACT_FILE):
    """The saved exact solves of one set, ordered by number: a dictionary of arrays."""
    saved = np.load(file)
    rows = np.flatnonzero(saved["set"] == set_name)
    rows = rows[np.argsort(saved["number"][rows])]
    return {key: saved[key][rows] for key in saved.files}


def provenance():
    """Where and with what a result was computed. Saved with every result."""
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=here, capture_output=True, text=True)
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        models = [line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")]
        cpu = models[0] if models else cpu
    return dict(commit=commit.stdout.strip() or "unknown", machine=platform.node(), cpu=cpu,
                threads=torch.get_num_threads(), numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__)
