"""
VFC (Variational Fair Clustering, Ziko et al., AAAI 2021), k-means version, ported to plain NumPy.

    labels, centers = run_vfc(X, s, k, seed=0, init_centers=None, lmbda=60.0)

Follows the official code (github.com/imtiazziko/Variational-Fair-Clustering, files
src/fair_clustering.py and src/bound_update.py) step by step. Differences:
  * no numba / numexpr / pyflann / multiprocessing (same maths, plain NumPy);
  * softmax and the multiplicative S update are computed in log space
    (mathematically identical, but cannot underflow to 0/0 on high-dimensional data);
  * re-initialisation after an empty cluster uses a seeded k-means, so runs are reproducible;
  * X is divided by one global constant (rescale=True) to match the scale the official
    lambda and L were tuned for; this does not change the k-means geometry;
  * the start is passed in (the benchmark's k-means centres); the official script starts
    from k-means++ seeds.
"""
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

LAST_RESTARTS = 0   # empty-cluster restores in the most recent run_vfc call: 0 = none, 1-3 = k-means
                    # restarts used, 4 = gave up and returned the last non-empty solution


def _sq_dists(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def _b_term(S, V_list, u_V):
    """Gradient of the fairness term (official compute_b_j, summed over groups). Shape (N, K)."""
    S_sum = np.maximum(S.sum(axis=0), 1e-20)              # soft size of each cluster
    b = np.zeros_like(S)
    for V_j, u_j in zip(V_list, u_V):
        R_j = u_j / S_sum                                  # (K,)
        V_S = np.maximum(V_j @ S, 1e-15)                   # soft count of group j in each cluster
        b += R_j[None, :] - (u_j * V_j)[:, None] / V_S[None, :]
    return b


def _bound_update(a_p, V_list, u_V, lmbda, L, max_iter=10_000, tol=1e-5):
    """Official bound_update: iterate the soft assignments S, return hard labels and S."""
    log_S = -a_p - logsumexp(-a_p, axis=1, keepdims=True)  # S = normalize(exp(-a_p))
    S, old_E = np.exp(log_S), np.inf
    for i in range(max_iter):
        log_S_in, S_in = log_S, S
        b = lmbda * _b_term(S_in, V_list, u_V)
        terms = (-a_p - b) / L
        log_S = log_S_in + terms - logsumexp(terms, axis=1, keepdims=True)    # S_in * softmax(terms)
        log_S = log_S - logsumexp(log_S, axis=1, keepdims=True)               # renormalise rows
        S = np.exp(log_S)
        E = np.nansum(S * np.log(np.maximum(S, 1e-15)) - S * np.log(np.maximum(S_in, 1e-15))
                      + a_p * S + b * S)
        if i > 1 and abs(E - old_E) <= tol * abs(old_E):
            break
        old_E = E
    return S.argmax(axis=1), S


def _energy(X, C, S, V_list, u_V, lmbda):
    """Official compute_energy_fair_clustering (k-means): clustering term + lambda * fairness term."""
    clustering_E = (S * _sq_dists(X, C)).sum()
    S_sum = np.maximum(S.sum(axis=0), 1e-20)
    fair_E = sum((u_j * (np.log(S_sum) - np.log(np.maximum(V_j @ S, 1e-20)))).sum()
                 for V_j, u_j in zip(V_list, u_V))
    return clustering_E + lmbda * fair_E


def run_vfc(X, s, k, seed=0, init_centers=None, lmbda=60.0, L=2.0, max_iter=100, rescale=True):
    """
    X: (n, d) features; s: (n,) group labels; k: number of clusters.
    lmbda: weight of the fairness term (0 = plain k-means; larger = fairer).
    L: the bound's Lipschitz constant (official default for k-means: 2.0).
    rescale: divide X by one constant so the average squared norm is 1. The official code
        L2-normalises every row, and its lambda and L are tuned for that scale. One global
        constant leaves the k-means geometry (and the k-means solution) unchanged.
    Returns (labels, centers); centers = mean of each final cluster in the ORIGINAL feature space.
    """
    X_orig = np.asarray(X, dtype=np.float64)
    c = np.sqrt(((X_orig - X_orig.mean(axis=0)) ** 2).sum(axis=1).mean()) if rescale else 1.0
    X = X_orig / c
    s = np.asarray(s)
    N = len(s)
    V_list = [(s == g).astype(float) for g in np.unique(s)]   # one indicator vector per group
    u_V = [V.sum() / N for V in V_list]                       # target proportions = data shares

    if init_centers is None:
        init_centers = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_orig).cluster_centers_
    C = np.asarray(init_centers, dtype=np.float64).copy() / c
    l = _sq_dists(X, C).argmin(axis=1)

    def restore(old_l, old_C, ts):
        """Official restore_nonempty_cluster: up to 3 fresh k-means restarts, then give up."""
        if ts > 2:
            return old_l, old_C, True
        km = KMeans(n_clusters=k, n_init=10, random_state=seed + ts + 1).fit(X)   # official: unseeded
        return km.labels_, km.cluster_centers_, False

    old_E, ts = 1e100, 0
    for i in range(max_iter):
        old_C, old_l = C.copy(), l.copy()
        if i > 0:                                             # k-means centre update
            C = np.array([X[l == j].mean(axis=0) for j in range(k)])
        a_p = _sq_dists(X, C)

        if lmbda != 0:
            if len(np.unique(a_p.argmin(axis=1))) != k:       # official check before the bound update
                l, C, trivial = restore(old_l, old_C, ts)
                ts += 1
                if trivial:
                    break
            l, S = _bound_update(a_p, V_list, u_V, lmbda, L)   # official: uses the a_p computed above
        else:
            S = np.eye(k)[l]                                  # official order: S from the old labels,
            l = a_p.argmin(axis=1)                            # then labels = nearest centre

        E = _energy(X, C, S, V_list, u_V, lmbda)

        if len(np.unique(l)) != k:                            # official check after the update
            l, C, trivial = restore(old_l, old_C, ts)
            ts += 1
            if trivial:
                break

        if i > 1 and abs(E - old_E) <= 1e-4 * abs(old_E):
            break
        old_E = E

    global LAST_RESTARTS
    LAST_RESTARTS = ts
    centers = np.array([X_orig[l == j].mean(axis=0) if (l == j).any() else C[j] * c for j in range(k)])
    return l, centers
