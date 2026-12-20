"""PCA for the gradient embedding, then the k-means centers for every embedding and number of prototypes.

  python -m scripts.make_centers

Writes results/gradient_directions.npy and results/centers/<name>.npz, with
  centers  q x embedding dimension, used by the softmax weights
  lambdas  q x 16, where the plug-in prototypes are solved

Always load the saved gradient_directions.npy together with the saved centers. The signs of PCA
directions are arbitrary, so recomputing one without the other can mismatch them.
"""
import os

import numpy as np

from radproxy.objective import RadiationObjective
from radproxy.proxy import (GradientEmbedding, ScaledLambda, equispaced_centers, kmeans_centers,
                            principal_directions)

os.makedirs("results/centers", exist_ok=True)
obj = RadiationObjective()
V = principal_directions(obj)
np.save("results/gradient_directions.npy", V.numpy())

for q in (5, 10, 20):
    for name, (centers, lambdas) in {"gradient": kmeans_centers(GradientEmbedding(obj, V), q),
                                     "lambda": kmeans_centers(ScaledLambda(), q),
                                     "equispaced": equispaced_centers(q)}.items():
        np.savez(f"results/centers/{name}_q{q}.npz", centers=centers, lambdas=lambdas)
