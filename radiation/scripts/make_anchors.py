"""Choose the anchors for every embedding and number of prototypes. Writes results/anchors/<name>.npy (q x 16).

  python -m scripts.make_anchors
"""
import os

import numpy as np

from radproxy.objective import RadiationObjective
from radproxy.proxy import GradientEmbedding, ScaledLambda, equispaced_anchors, kmeans_anchors, load_probe_plans

os.makedirs("results/anchors", exist_ok=True)
gradient = GradientEmbedding(RadiationObjective(), load_probe_plans())
for q in (5, 10, 20):
    np.save(f"results/anchors/gradient_q{q}.npy", kmeans_anchors(gradient, q))
    np.save(f"results/anchors/lambda_q{q}.npy", kmeans_anchors(ScaledLambda(), q))
    np.save(f"results/anchors/equispaced_q{q}.npy", equispaced_anchors(q))
