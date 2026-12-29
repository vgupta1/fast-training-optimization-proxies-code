"""The curvature bound L of h, which sets the unit of the step size (see radproxy.training).
Writes results/curvature_bound.npy.

  python -m scripts.make_curvature_bound
"""
import numpy as np

from radproxy.objective import RadiationObjective
from radproxy.training import CURVATURE_FILE, curvature_bound

L = curvature_bound(RadiationObjective())
np.save(CURVATURE_FILE, L)
print(f"curvature bound L = {L:.2f}")
