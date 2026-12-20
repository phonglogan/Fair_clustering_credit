"""
SFC (Scalable Fair Clustering, Backurs et al., ICML 2019): fairlet decomposition, then clustering.

    labels, centers = run_sfc(X, s, k, seed=0, init_centers=None, p=1, q=5)

The fairlet decomposition (TreeNode ... build_quadtree_aux below) is copied from the authors'
fairtree.py (github.com/talwagner/fair_clustering, MIT licence, (c) 2018-2019 MIT) with only
three changes: the global fairlet lists are reset on every call, the quadtree's random shift
uses a seeded generator, and Python 3 `range` objects are converted to lists.
The official script then runs MATLAB k-medoids on the fairlet centres; here scikit-learn
k-means is used instead (MATLAB is not available, and the benchmark measures k-means cost).
"""
from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans

EPSILON = 0.0001
FAIRLETS = []
FAIRLET_CENTERS = []


# ---------------------------------------------------------------- copied from fairtree.py
class TreeNode:

    def __init__(self):
        self.children = []

    def set_cluster(self, cluster):
        self.cluster = cluster

    def add_child(self, child):
        self.children.append(child)

    def populate_colors(self, colors):
        "Populate auxiliary lists of red and blue points for each node, bottom-up"
        self.reds = []
        self.blues = []
        if len(self.children) == 0:
            for i in self.cluster:
                if colors[i] == 0:
                    self.reds.append(i)
                else:
                    self.blues.append(i)
        else:
            for child in self.children:
                child.populate_colors(colors)
                self.reds.extend(child.reds)
                self.blues.extend(child.blues)


def balanced(p, q, r, b):
    if r == 0 and b == 0:
        return True
    if r == 0 or b == 0:
        return False
    return min(r * 1. / b, b * 1. / r) >= p * 1. / q


def make_fairlet(points, dataset):
    "Adds fairlet to fairlet decomposition, returns median cost"
    FAIRLETS.append(points)
    cost_list = [sum([np.linalg.norm(dataset[center, :] - dataset[point, :]) for point in points])
                 for center in points]
    cost, center = min((cost, center) for (center, cost) in enumerate(cost_list))
    FAIRLET_CENTERS.append(points[center])
    return cost


def basic_fairlet_decomposition(p, q, blues, reds, dataset):
    """Vanilla (p,q)-fairlet decomposition of given points (Lemma 3 in the NIPS17 paper)."""
    assert p <= q, "Please use balance parameters in the correct order"
    if len(reds) < len(blues):
        temp = blues
        blues = reds
        reds = temp
    R = len(reds)
    B = len(blues)
    assert balanced(p, q, R, B), "Input sets are unbalanced: " + str(R) + "," + str(B)

    if R == 0 and B == 0:
        return 0

    b0 = 0
    r0 = 0
    cost = 0
    while (R - r0) - (B - b0) >= q - p and R - r0 >= q and B - b0 >= p:
        cost += make_fairlet(reds[r0:r0 + q] + blues[b0:b0 + p], dataset)
        r0 += q
        b0 += p
    if R - r0 + B - b0 >= 1 and R - r0 + B - b0 <= p + q:
        cost += make_fairlet(reds[r0:] + blues[b0:], dataset)
        r0 = R
        b0 = B
    elif R - r0 != B - b0 and B - b0 >= p:
        cost += make_fairlet(reds[r0:r0 + (R - r0) - (B - b0) + p] + blues[b0:b0 + p], dataset)
        r0 += (R - r0) - (B - b0) + p
        b0 += p
    assert R - r0 == B - b0, "Error in computing fairlet decomposition"
    for i in range(R - r0):
        cost += make_fairlet([reds[r0 + i], blues[b0 + i]], dataset)
    return cost


def node_fairlet_decomposition(p, q, node, dataset, donelist, depth):

    if len(node.children) == 0:
        node.reds = [i for i in node.reds if donelist[i] == 0]
        node.blues = [i for i in node.blues if donelist[i] == 0]
        assert balanced(p, q, len(node.reds), len(node.blues)), "Reached unbalanced leaf"
        return basic_fairlet_decomposition(p, q, node.blues, node.reds, dataset)

    for child in node.children:
        child.reds = [i for i in child.reds if donelist[i] == 0]
        child.blues = [i for i in child.blues if donelist[i] == 0]

    R = [len(child.reds) for child in node.children]
    B = [len(child.blues) for child in node.children]

    if sum(R) == 0 or sum(B) == 0:
        assert sum(R) == 0 and sum(B) == 0, \
            "One color class became empty for this node while the other did not"
        return 0

    NR = 0
    NB = 0

    # Phase 1: Add must-remove nodes
    for i in range(len(node.children)):
        if R[i] >= B[i]:
            must_remove_red = max(0, R[i] - int(np.floor(B[i] * q * 1. / p)))
            R[i] -= must_remove_red
            NR += must_remove_red
        else:
            must_remove_blue = max(0, B[i] - int(np.floor(R[i] * q * 1. / p)))
            B[i] -= must_remove_blue
            NB += must_remove_blue

    if NR >= NB:
        missing = max(0, int(np.ceil(NR * p * 1. / q)) - NB)
    else:
        missing = max(0, int(np.ceil(NB * p * 1. / q)) - NR)

    # Phase 2: Add may-remove nodes until (NR,NB) is balanced or until no more such nodes
    for i in range(len(node.children)):
        if missing == 0:
            assert balanced(p, q, NR, NB), "Something went wrong"
            break
        if NR >= NB:
            may_remove_blue = B[i] - int(np.ceil(R[i] * p * 1. / q))
            remove_blue = min(may_remove_blue, missing)
            B[i] -= remove_blue
            NB += remove_blue
            missing -= remove_blue
        else:
            may_remove_red = R[i] - int(np.ceil(B[i] * p * 1. / q))
            remove_red = min(may_remove_red, missing)
            R[i] -= remove_red
            NR += remove_red
            missing -= remove_red

    # Phase 3: Add unsaturated fairlets until (NR,NB) is balanced
    for i in range(len(node.children)):
        if balanced(p, q, NR, NB):
            break
        if R[i] >= B[i]:
            num_saturated_fairlets = int(R[i] / q)
            excess_red = R[i] - q * num_saturated_fairlets
            excess_blue = B[i] - p * num_saturated_fairlets
        else:
            num_saturated_fairlets = int(B[i] / q)
            excess_red = R[i] - p * num_saturated_fairlets
            excess_blue = B[i] - q * num_saturated_fairlets
        R[i] -= excess_red
        NR += excess_red
        B[i] -= excess_blue
        NB += excess_blue

    assert balanced(p, q, NR, NB), "Constructed node sets are unbalanced"

    reds = []
    blues = []
    for i in range(len(node.children)):
        for j in node.children[i].reds[R[i]:]:
            reds.append(j)
            donelist[j] = 1
        for j in node.children[i].blues[B[i]:]:
            blues.append(j)
            donelist[j] = 1

    assert len(reds) == NR and len(blues) == NB, "Something went horribly wrong"

    return basic_fairlet_decomposition(p, q, blues, reds, dataset) + \
        sum([node_fairlet_decomposition(p, q, child, dataset, donelist, depth + 1)
             for child in node.children])


def tree_fairlet_decomposition(p, q, root, dataset, colors):
    "Main fairlet clustering function, returns cost wrt original metric (not tree metric)"
    assert p <= q, "Please use balance parameters in the correct order"
    root.populate_colors(colors)
    assert balanced(p, q, len(root.reds), len(root.blues)), "Dataset is unbalanced"
    root.populate_colors(colors)
    donelist = [0] * dataset.shape[0]
    return node_fairlet_decomposition(p, q, root, dataset, donelist, 0)


def build_quadtree(dataset, rng, max_levels=0, random_shift=True):
    "If max_levels=0 there no level limit, quadtree will partition until all clusters are singletons"
    dimension = dataset.shape[1]
    lower = np.amin(dataset, axis=0)
    upper = np.amax(dataset, axis=0)

    shift = np.zeros(dimension)
    if random_shift:
        for d in range(dimension):
            spread = upper[d] - lower[d]
            shift[d] = rng.uniform(0, spread)          # official: np.random.uniform (unseeded)
            upper[d] += spread

    return build_quadtree_aux(dataset, list(range(dataset.shape[0])), lower, upper, max_levels, shift)


def build_quadtree_aux(dataset, cluster, lower, upper, max_levels, shift):
    dimension = dataset.shape[1]
    cell_too_small = True
    for i in range(dimension):
        if upper[i] - lower[i] > EPSILON:
            cell_too_small = False

    node = TreeNode()
    if max_levels == 1 or len(cluster) <= 1 or cell_too_small:
        node.set_cluster(cluster)
        return node

    midpoint = 0.5 * (lower + upper)
    subclusters = defaultdict(list)
    for i in cluster:
        subclusters[tuple([dataset[i, d] + shift[d] <= midpoint[d] for d in range(dimension)])].append(i)
    for edge, subcluster in subclusters.items():
        sub_lower = np.zeros(dimension)
        sub_upper = np.zeros(dimension)
        for d in range(dimension):
            if edge[d]:
                sub_lower[d] = lower[d]
                sub_upper[d] = midpoint[d]
            else:
                sub_lower[d] = midpoint[d]
                sub_upper[d] = upper[d]
        node.add_child(build_quadtree_aux(dataset, subcluster, sub_lower, sub_upper, max_levels - 1, shift))
    return node


# ---------------------------------------------------------------- benchmark wrapper
def run_sfc(X, s, k, seed=0, init_centers=None, p=1, q=5):
    """
    X: (n, d) features; s: (n,) groups coded 0/1; k: number of clusters.
    p, q: coprime integers, p <= q. Every fairlet (and hence every final cluster) has
          min(#group0 / #group1, #group1 / #group0) >= p / q. p/q must not exceed the data's balance.
    init_centers: starting centres for the k-means step on the fairlet centres (optional).
    Returns (labels, centers); centers = mean of each final cluster in the original feature space.
    """
    X = np.asarray(X, dtype=np.float64)
    s = np.asarray(s).astype(int)
    n0, n1 = (s == 0).sum(), (s == 1).sum()
    if min(n0, n1) / max(n0, n1) < p / q:
        raise ValueError(f"p/q = {p}/{q} is above the data's balance {min(n0, n1) / max(n0, n1):.3f}")

    FAIRLETS.clear()
    FAIRLET_CENTERS.clear()
    rng = np.random.default_rng(seed)

    # 1. fairlet decomposition (official code)
    root = build_quadtree(X, rng)
    tree_fairlet_decomposition(p, q, root, X, list(s))

    # 2. cluster the fairlet centres (official: MATLAB k-medoids; here k-means)
    F = X[FAIRLET_CENTERS]
    if init_centers is not None:
        km = KMeans(n_clusters=k, init=np.asarray(init_centers, dtype=np.float64), n_init=1).fit(F)
    else:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(F)

    # 3. every point joins the cluster of its fairlet's centre
    labels = np.empty(len(s), dtype=int)
    for fairlet, lab in zip(FAIRLETS, km.labels_):
        labels[fairlet] = lab

    centers = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else km.cluster_centers_[j]
                        for j in range(k)])
    return labels, centers
