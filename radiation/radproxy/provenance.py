"""The record of where a result was computed. Every script saves it next to its results."""
import os
import platform
import subprocess

import numpy as np
import scipy
import torch


def provenance():
    """Where and with what a result was computed. Saved with every result."""
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=here, capture_output=True, text=True)
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        models = [line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")]
        cpu = models[0] if models else cpu
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()   # given to this job
    return dict(commit=commit.stdout.strip() or "unknown", machine=platform.node(), cpu=cpu, cores=cores,
                threads=torch.get_num_threads(), numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__)
