"""
FCA (Fair Clustering via Alignment, Kim et al., ICML 2025) wrapped for the benchmark.

    labels, centers = run_fca(X, s, k, seed=0, init_centers=None, epsilon=0.0)

Uses the authors' own functions from the cloned repository in ./FCA_repo (MIT licence).
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent / "FCA_repo"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.FCA.optimization import (estimate_eta_threshold_global, optimize_W_from_threshold,
                                  optimize_coupling, optimize_centers_global)
from src.FCA.assignment import assigning


def _blocks(n, L, rng):
    """Shuffle 0..n-1 and cut into L nearly equal blocks."""
    return np.array_split(rng.permutation(n), L)


def run_fca(X, s, k, seed=0, init_centers=None, epsilon=0.0, iters=50,
            batch_size=1024, center_type="mean", eta_pairs=200_000, num_threads=1):
    """
    X: (n, d) features; s: (n,) groups coded 0/1; k: number of clusters.
    epsilon in [0, 1]: 0 = fully fair (maximum alignment), 1 = plain k-means.
    center_type: "mean" -> centres = mean of each cluster in the original feature space
                 "fca"  -> the centres FCA itself learns (fitted on aligned points)
    Returns (labels, centers) for the training points, in the same order as X.
    """
    X = np.asarray(X, dtype=np.float32)
    s = np.asarray(s)
    idx0, idx1 = np.where(s == 0)[0], np.where(s == 1)[0]
    X0, X1 = X[idx0], X[idx1]
    n0, n1 = len(idx0), len(idx1)
    pi_0, pi_1 = n0 / (n0 + n1), n1 / (n0 + n1)

    if init_centers is None:
        from sklearn.cluster import KMeans
        init_centers = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).cluster_centers_
    centers = np.asarray(init_centers, dtype=np.float32).copy()

    L = max(1, min(n0, n1) // batch_size)       # number of blocks, as in the official code
    for it in range(1, iters + 1):
        rng = np.random.default_rng(seed + it)
        b0, b1 = _blocks(n0, L, rng), _blocks(n1, L, rng)

        # 1. threshold that decides which pairs are aligned (set by epsilon)
        thr = estimate_eta_threshold_global(X0, X1, pi_0, pi_1, centers,
                                            epsilon=epsilon, n_pairs=eta_pairs, seed=seed + it)
        xs_b, Ws, TAs, gammas = [], [], [], []
        for i0, i1 in zip(b0, b1):
            xs = [X0[i0], X1[i1]]
            # 2. which pairs use the fair (aligned) cost
            W = optimize_W_from_threshold(xs, pi_0, pi_1, centers, thr)
            # 3. optimal transport: match group-0 applicants to group-1 applicants
            TA, gamma, _, _ = optimize_coupling(xs, W, centers, pi_0=pi_0, pi_1=pi_1,
                                                numItermax=1_000_000, numThreads=num_threads)
            xs_b.append(xs); Ws.append(W); TAs.append(TA); gammas.append(gamma / L)

        # 4. new centres: weighted k-means on the aligned points
        centers = optimize_centers_global(xs_b, Ws, TAs, gammas, centers=centers, K=k,
                                          pi_0=pi_0, pi_1=pi_1, seed=seed + it)
        # 5. hard cluster label for every training applicant
        _, (z0, z1) = assigning(xs_b, Ws, TAs, gammas, centers=centers, K=k,
                                deterministic=True, seed=seed + it)

    # assigning() returns labels in block order -> map them back to the original rows
    labels = np.empty(len(s), dtype=int)
    labels[idx0[np.concatenate(b0)]] = z0
    labels[idx1[np.concatenate(b1)]] = z1

    if center_type == "fca":
        return labels, centers.astype(np.float64)
    means = centers.astype(np.float64).copy()
    for j in range(k):
        if (labels == j).any():
            means[j] = X[labels == j].mean(axis=0)
    return labels, means
