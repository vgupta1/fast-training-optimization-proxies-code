"""PCA for the gradient embedding, then the k-means centers for every embedding and number of prototypes.

  python -m scripts.make_centers

Writes results/gradient_directions.npy and results/centers/<name>.npz, with
  embedding  "gradient" or "lambda": the space the centers are in (read by radproxy.proxy.load_embedding)
  centers    q x embedding dimension, used by the softmax weights
  lambdas    q x 16, where the plug-in prototypes are solved

Always load the saved gradient_directions.npy together with the saved centers. The signs of PCA
directions are arbitrary, so recomputing one without the other can mismatch them.
"""
import os

import numpy as np

from radproxy.objective import RadiationObjective
from radproxy.proxy import (GradientEmbedding, ScaledLambda, kmeans_centers, principal_directions,
                            random_centers)

os.makedirs("results/centers", exist_ok=True)
obj = RadiationObjective()
V = principal_directions(obj)
np.save("results/gradient_directions.npy", V.numpy())

gradient = GradientEmbedding(obj, V)


def save(name, embedding, centers, lambdas):
    np.savez(f"results/centers/{name}.npz", embedding=embedding, centers=centers, lambdas=lambdas)


for q in (5, 10, 20):
    save(f"gradient_q{q}", "gradient", *kmeans_centers(gradient, q))
    save(f"lambda_q{q}", "lambda", *kmeans_centers(ScaledLambda(), q))
    for seed in (101, 102, 103):   # random draws as centers, in the gradient embedding
        save(f"random{seed}_q{q}", "gradient", *random_centers(gradient, q, seed))
