"""
benchmark_utils.py - shared code for the fair clustering credit-scoring benchmark.

Every Main-<dataset>.ipynb loads its own data (file, protected attribute, features) and then
uses only this module, so every dataset runs identical code.

    import benchmark_utils as bu
    methods = bu.standard_methods()
    results = bu.run_benchmark(X, s, y_bad, amount, seeds=range(30), ks=[2, 3, 4, 5, 6],
                               methods=methods, out_csv="results_<dataset>_v1.csv")

Sections: 1 split, 2 geometry, 3 own methods, 4 metrics, 5 scorecards, 6 experiment
          7 statistics, 8 figures
"""
import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from scipy.stats import t as t_dist, wilcoxon
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =============================================================================== 1. split
def make_split(X, s, y, amount, seed, test_size=0.3):
    """70/30 split stratified by label x group; the scaler is fitted on the training part only."""
    X = np.asarray(X, dtype=float)
    s, y, amount = np.asarray(s), np.asarray(y), np.asarray(amount, dtype=float)
    strata = 2 * y + s
    idx_tr, idx_te = train_test_split(np.arange(len(s)), test_size=test_size,
                                      random_state=seed, stratify=strata)
    sc = StandardScaler().fit(X[idx_tr])
    return {"X_train": sc.transform(X[idx_tr]), "X_test": sc.transform(X[idx_te]),
            "s_train": s[idx_tr], "s_test": s[idx_te],
            "y_train": y[idx_tr], "y_test": y[idx_te],
            "amount_test": amount[idx_te]}


# =============================================================================== 2. geometry
def sq_dists(X, centers):
    """(n, k) squared Euclidean distances from each point to each centre."""
    return ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def recompute_centers(X, labels, old_centers):
    """Mean of each cluster; an empty cluster keeps its old centre."""
    C = old_centers.copy()
    for j in range(C.shape[0]):
        if (labels == j).any():
            C[j] = X[labels == j].mean(axis=0)
    return C


def sse(X, labels):
    """k-means cost measured at each cluster's mean."""
    return sum(((X[labels == j] - X[labels == j].mean(axis=0)) ** 2).sum()
               for j in np.unique(labels))


def costs_at_means(X, labels):
    """Each applicant's squared distance to the mean of their own cluster."""
    c = np.empty(len(X))
    for j in np.unique(labels):
        m = labels == j
        c[m] = ((X[m] - X[m].mean(axis=0)) ** 2).sum(axis=1)
    return c


# =============================================================================== 3. own methods
def fair_assignment(X, centers, s, delta, time_limit=60, relax=False):
    """
    Bera et al. (2019)-style fair assignment to fixed centres: minimise total squared distance
    with every cluster's share of each group within [r(1 - delta), r / (1 - delta)].
    relax=False: exact 0/1 program (HiGHS). relax=True: the LP relaxation, rounded by argmax,
    for data too large for the 0/1 program (constraints may then be violated slightly).
    """
    n, k = X.shape[0], centers.shape[0]
    D = sq_dists(X, centers)
    r = s.mean()
    shares = {1: r, 0: 1 - r}

    rows = np.repeat(np.arange(n), k)
    A_assign = csr_matrix((np.ones(n * k), (rows, np.arange(n * k))), shape=(n, n * k))

    rr, cc, vv, row = [], [], [], 0
    for j in range(k):
        cols_j = np.arange(n) * k + j
        for g, rg in shares.items():
            in_g = (s == g).astype(float)
            alpha, beta = rg / (1 - delta), rg * (1 - delta)
            rr.append(np.full(n, row)); cc.append(cols_j); vv.append(in_g - alpha); row += 1
            rr.append(np.full(n, row)); cc.append(cols_j); vv.append(beta - in_g); row += 1
    A_fair = csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                        shape=(row, n * k))

    res = milp(c=D.ravel(),
               constraints=[LinearConstraint(A_assign, 1, 1), LinearConstraint(A_fair, -np.inf, 0)],
               integrality=np.zeros(n * k) if relax else np.ones(n * k), bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    if res.x is None:
        raise RuntimeError(f"No fair assignment found: {res.message}")
    return res.x.reshape(n, k).argmax(axis=1)


def fair_postprocess(X, s, init_centers, delta, relax=False):
    """One fair assignment to the k-means centres, then centres moved to the cluster means."""
    lab = fair_assignment(X, init_centers, s, delta, relax=relax)
    return lab, recompute_centers(X, lab, init_centers)


def fair_kmeans_iterative(X, s, init_centers, delta, max_iter=10, relax=False):
    """Lloyd's loop with the nearest-centre step replaced by the fair assignment."""
    ctrs, labels = init_centers.copy(), None
    for it in range(max_iter):
        new = fair_assignment(X, ctrs, s, delta, relax=relax)
        ctrs = recompute_centers(X, new, ctrs)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
    return new, ctrs


def socially_fair_kmeans(X, s, init_centers, max_iter=50, tol=1e-6):
    """Fair-Lloyd (Ghadiri et al. 2021), two groups: minimise the worse group's average cost."""
    k, d = init_centers.shape
    NA, NB = (s == 0).sum(), (s == 1).sum()
    ctrs, prev = init_centers.copy(), np.inf
    for _ in range(max_iter):
        labels = sq_dists(X, ctrs).argmin(axis=1)
        cnt, mu, sse_g = {}, {}, {}
        for g in (0, 1):
            cnt[g], mu[g], sse_g[g] = np.zeros(k), np.zeros((k, d)), np.zeros(k)
            for j in range(k):
                m = (labels == j) & (s == g)
                cnt[g][j] = m.sum()
                if m.any():
                    mu[g][j] = X[m].mean(axis=0)
                    sse_g[g][j] = ((X[m] - mu[g][j]) ** 2).sum()

        def centers_at(t):
            wA, wB = (1 - t) * cnt[0] / NA, t * cnt[1] / NB
            C = ctrs.copy()
            ok = (wA + wB) > 0
            C[ok] = (wA[ok, None] * mu[0][ok] + wB[ok, None] * mu[1][ok]) / (wA + wB)[ok, None]
            return C

        def group_costs(C):
            return [(sse_g[g].sum() + (cnt[g] * ((mu[g] - C) ** 2).sum(axis=1)).sum()) / N
                    for g, N in ((0, NA), (1, NB))]

        gap = lambda t: group_costs(centers_at(t))[0] - group_costs(centers_at(t))[1]
        if gap(0) >= 0:
            t = 0.0
        elif gap(1) <= 0:
            t = 1.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
            t = (lo + hi) / 2

        ctrs = centers_at(t)
        obj = max(group_costs(ctrs))
        if abs(prev - obj) <= tol * prev:
            break
        prev = obj
    return sq_dists(X, ctrs).argmin(axis=1), ctrs


def kmeans_fair_select(X, s, k, seed, n_starts=50, tol=0.01):
    """
    Many single-start k-means runs; among those whose cost is within (1 + tol) of the best,
    keep the one with the lowest training composition deviation. The result is an ordinary
    k-means solution, so new applicants assigned to the nearest centre get the same composition.
    Found in the Taiwan pilot (near-equal-cost k-means solutions differ strongly in fairness).
    Note: it does not use the shared k-means start; trying many starts is the method.
    """
    sols = []
    for r in range(n_starts):
        kr = KMeans(n_clusters=k, n_init=1, random_state=seed * 1000 + r).fit(X)
        sols.append((sse(X, kr.labels_), composition_metrics(kr.labels_, s)["weighted_dev"], kr))
    best = min(c for c, _, _ in sols)
    cost, dev, chosen = min([x for x in sols if x[0] <= (1 + tol) * best], key=lambda x: x[1])
    return chosen.labels_, chosen.cluster_centers_, {"select_pof_vs_best_start": cost / best}


# =============================================================================== 4. metrics
def composition_metrics(labels, s, min_size=20):
    """weighted_dev: size-weighted |cluster share of group 1 - overall share|; max_dev_big: worst cluster >= min_size."""
    r = s.mean()
    devs, sizes, devs_big = [], [], []
    for j in np.unique(labels):
        m = labels == j
        dev = abs(s[m].mean() - r)
        devs.append(dev); sizes.append(m.sum())
        if m.sum() >= min_size:
            devs_big.append(dev)
    return {"weighted_dev": np.average(devs, weights=sizes),
            "max_dev_big": max(devs_big) if devs_big else np.nan}


def decision_metrics(y, p_bad, s, amount, accept_rate=0.7, interest=0.10, lgd=0.60):
    """Approve the accept_rate share with the lowest predicted P(bad); group 1 = protected group."""
    order = np.argsort(p_bad, kind="stable")
    approved = np.zeros(len(y), dtype=bool)
    approved[order[: int(round(accept_rate * len(y)))]] = True
    good = y == 0
    rate = lambda mask: approved[mask].mean()
    a1, a0 = rate(s == 1), rate(s == 0)
    tpr1, tpr0 = rate(good & (s == 1)), rate(good & (s == 0))
    fpr1, fpr0 = rate(~good & (s == 1)), rate(~good & (s == 0))
    profit = interest * amount[approved & good].sum() - lgd * amount[approved & ~good].sum()
    ppv = lambda mask: good[approved & mask].mean() if (approved & mask).any() else np.nan
    return {
        "auc": roc_auc_score(y, p_bad),
        "approval_g1": a1, "approval_g0": a0,
        "spd": a1 - a0,
        "di_ratio": a1 / a0,
        "eod": tpr1 - tpr0,
        "ped": fpr1 - fpr0,                                  # predictive equality: approval rate among bads
        "eq_odds_diff": abs(tpr1 - tpr0) + abs(fpr1 - fpr0),
        "ppd": ppv(s == 1) - ppv(s == 0),                    # predictive parity: share good among approved
        "abroca": abroca(y, p_bad, s),
        "bad_rate_approved": y[approved].mean(),
        "profit_per_applicant": profit / len(y),
    }


def abroca(y, p_bad, s, n_grid=1001):
    """Absolute between-ROC area (Gardner et al. 2019): area between the two groups' ROC curves."""
    from sklearn.metrics import roc_curve
    grid = np.linspace(0, 1, n_grid)
    tprs = []
    for g in (1, 0):
        m = s == g
        if len(np.unique(y[m])) < 2:
            return np.nan
        fpr, tpr, _ = roc_curve(y[m], p_bad[m])
        tprs.append(np.interp(grid, fpr, tpr))
    return np.trapezoid(np.abs(tprs[0] - tprs[1]), grid) if hasattr(np, "trapezoid") else \
        np.trapz(np.abs(tprs[0] - tprs[1]), grid)


def random_floor(s_test, k, seed, n_draws=50):
    """Composition deviation of a completely random clustering of the test set (chance level)."""
    rng = np.random.default_rng(seed)
    return np.mean([composition_metrics(rng.integers(0, k, len(s_test)), s_test)["weighted_dev"]
                    for _ in range(n_draws)])


# =============================================================================== 5. scorecards
def fit_segment_models(X, y, labels, min_size=50, min_each=20):
    models = {}
    for j in np.unique(labels):
        m = labels == j
        n_bad = y[m].sum(); n_good = m.sum() - n_bad
        if m.sum() >= min_size and n_bad >= min_each and n_good >= min_each:
            models[j] = LogisticRegression(C=0.1, max_iter=2000).fit(X[m], y[m])
    return models


def predict_segments(models, fallback, X, labels):
    p = fallback.predict_proba(X)[:, 1]
    for j, model in models.items():
        m = labels == j
        if m.any():
            p[m] = model.predict_proba(X[m])[:, 1]
    return p


# =============================================================================== 6. experiment
def standard_methods(deltas=(0.3, 0.1, 0.05), iter_delta=0.1, fca_eps=(0.0, 0.05), fca_iters=20,
                     fca_batch=1024, vfc_lams=(60.0, 300.0), sfc_pq=((1, 5), (2, 9)),
                     select_tols=(0.005, 0.02), n_starts=50, relax=False):
    """
    The benchmark's method list: (name, fn) with fn(X, s, k, seed, init_centers) returning
    (labels, centers) or (labels, centers, {extra columns}).
    Defaults = the South German settings. Per dataset, re-tune fca_eps / vfc_lams / sfc_pq,
    set fca_batch (memory) and fca_iters (time); relax=True only if the 0/1 program is too slow.
    """
    import vfc_method
    from fca_method import run_fca
    from sfc_method import run_sfc

    def vfc(X, s, k, seed, cen, lam):
        lab, ctr = vfc_method.run_vfc(X, s, k, seed=seed, init_centers=cen, lmbda=lam)
        return lab, ctr, {"vfc_restarts": getattr(vfc_method, "LAST_RESTARTS", np.nan)}

    m = []
    for d in deltas:
        m.append((f"fair_assign_d{d}",
                  lambda X, s, k, seed, cen, d=d: fair_postprocess(X, s, cen, d, relax=relax)))
    m.append((f"fair_iter_d{iter_delta}",
              lambda X, s, k, seed, cen: fair_kmeans_iterative(X, s, cen, iter_delta, relax=relax)))
    m.append(("socially_fair", lambda X, s, k, seed, cen: socially_fair_kmeans(X, s, cen)))
    for eps in fca_eps:
        m.append((f"fca_e{eps}_mean",
                  lambda X, s, k, seed, cen, eps=eps: run_fca(X, s, k, seed=seed, init_centers=cen,
                                                              epsilon=eps, iters=fca_iters,
                                                              batch_size=fca_batch,
                                                              center_type="mean")))
    for lam in vfc_lams:
        m.append((f"vfc_l{lam:g}", lambda X, s, k, seed, cen, lam=lam: vfc(X, s, k, seed, cen, lam)))
    for p, q in sfc_pq:
        m.append((f"sfc_{p}_{q}",
                  lambda X, s, k, seed, cen, p=p, q=q: run_sfc(X, s, k, seed=seed, init_centers=cen,
                                                               p=p, q=q)))
    for tol in select_tols:
        m.append((f"kmeans_select_t{tol:g}",
                  lambda X, s, k, seed, cen, tol=tol: kmeans_fair_select(X, s, k, seed,
                                                                         n_starts=n_starts, tol=tol)))
    return m


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, time.perf_counter() - t0


def run_once(split, k, seed, methods, accept_rate=0.7):
    """All methods for one split and one k; one row per method plus the portfolio reference."""
    Xtr, Xte = split["X_train"], split["X_test"]
    s_tr, s_te, y_tr, y_te = split["s_train"], split["s_test"], split["y_train"], split["y_test"]
    amt_te = split["amount_test"]
    portfolio = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, y_tr)

    km, t_km = timed(KMeans(n_clusters=k, n_init=10, random_state=seed).fit, Xtr)
    cen, base = km.cluster_centers_, sse(Xtr, km.labels_)
    out = {"kmeans": (km.labels_, km.predict(Xte), t_km, {})}

    for name, fn in methods:
        try:
            res, secs = timed(fn, Xtr, s_tr, k, seed, cen)
        except (RuntimeError, ValueError) as e:
            print(f"seed {seed}, k {k}, {name}: {e}")
            continue
        lab, ctr = res[0], res[1]
        info = res[2] if len(res) > 2 else {}
        out[name] = (lab, sq_dists(Xte, ctr).argmin(axis=1), secs, info)

    p_port = portfolio.predict_proba(Xte)[:, 1]
    rows = [{"seed": seed, "k": k, "method": "portfolio",
             **decision_metrics(y_te, p_port, s_te, amt_te, accept_rate)}]
    for name, (lab_tr, lab_te, secs, info) in out.items():
        models = fit_segment_models(Xtr, y_tr, lab_tr)
        p = predict_segments(models, portfolio, Xte, lab_te)
        rates = {j: y_tr[lab_tr == j].mean() for j in np.unique(lab_tr)}
        score_te = np.array([rates.get(j, y_tr.mean()) for j in lab_te])
        c = costs_at_means(Xtr, lab_tr)
        cost_g1, cost_g0 = c[s_tr == 1].mean(), c[s_tr == 0].mean()
        rows.append({"seed": seed, "k": k, "method": name,
                     "pof": c.sum() / base,
                     "dev_train": composition_metrics(lab_tr, s_tr)["weighted_dev"],
                     "dev_test": composition_metrics(lab_te, s_te)["weighted_dev"],
                     "risk_auc_test": roc_auc_score(y_te, score_te) if len(np.unique(score_te)) > 1 else 0.5,
                     "min_cluster": np.bincount(lab_tr, minlength=k).min(),
                     "n_models": len(models),
                     "cost_g1": cost_g1, "cost_g0": cost_g0,
                     "social_cost_max": max(cost_g1, cost_g0),
                     "social_cost_ratio": max(cost_g1, cost_g0) / min(cost_g1, cost_g0),
                     "seconds": secs,
                     **info,
                     **decision_metrics(y_te, p, s_te, amt_te, accept_rate)})
    return rows


def run_benchmark(X, s, y, amount, seeds, ks, methods, accept_rate=0.7, out_csv=None, n_floor=50):
    """Loop over seeds x k; adds the noise floor; saves after every seed if out_csv is given."""
    all_rows, t0 = [], time.time()
    for seed in seeds:
        split = make_split(X, s, y, amount, seed)
        for k in ks:
            rows = run_once(split, k, seed, methods, accept_rate)
            floor = random_floor(split["s_test"], k, seed, n_floor)
            for r in rows:
                r["dev_floor"] = floor
                if "dev_test" in r:
                    r["dev_test_excess"] = r["dev_test"] - floor
            all_rows += rows
        if out_csv:
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
        print(f"seed {seed} done after {time.time() - t0:.0f} s")
    return pd.DataFrame(all_rows)


def compare_runs(saved, new, cols=("pof", "dev_train", "dev_test")):
    """Largest absolute difference per method between two result tables (same seed, k, method)."""
    m = saved.merge(new, on=["seed", "k", "method"], suffixes=("_saved", "_new"))
    for c in cols:
        m[f"{c}_diff"] = (m[f"{c}_saved"] - m[f"{c}_new"]).abs()
    return m.groupby("method")[[f"{c}_diff" for c in cols]].max()


LEGACY_NAMES = {"approval_young": "approval_g1", "approval_older": "approval_g0",
                "cost_young": "cost_g1", "cost_older": "cost_g0"}


def rename_legacy(results):
    """Old German result files used young/older column names; map them to the generic g1/g0."""
    return results.rename(columns=LEGACY_NAMES)


def add_methods(saved, X, s, y, amount, seeds, ks, methods, out_csv=None, accept_rate=0.7):
    """
    Run only `methods` on the same splits and append their rows to an existing result table.
    Also re-runs k-means on every split and returns the largest |difference| from the saved
    k-means rows, which should be 0 (same splits, same baseline).
    """
    new = run_benchmark(X, s, y, amount, seeds, ks, methods, accept_rate=accept_rate)
    names = [n for n, _ in methods]
    check = compare_runs(saved[saved.method == "kmeans"], new[new.method == "kmeans"])
    merged = pd.concat([rename_legacy(saved[~saved.method.isin(names)]),
                        new[new.method.isin(names)]], ignore_index=True)
    if out_csv:
        merged.to_csv(out_csv, index=False)
    return merged, check


# =============================================================================== 7. statistics
def mean_ci(x):
    """'mean +/- half-width of the t-based 95% interval'."""
    x = x.dropna(); n = len(x)
    if n < 2:
        return f"{x.mean():.3f}"
    half = t_dist.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return f"{x.mean():.3f} \u00b1 {half:.3f}"


def holm(pvals):
    p = np.asarray(pvals, dtype=float); order = np.argsort(p); m = len(p)
    adj, running = np.empty(m), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def _wilcoxon_p(diff):
    return wilcoxon(diff).pvalue if (diff != 0).any() else 1.0


def summary_table(results, cols, k=None):
    """mean +/- 95% CI per method (optionally for one k)."""
    r = results if k is None else results[results["k"] == k]
    return r.groupby("method")[[c for c in cols if c in r.columns]].agg(mean_ci)


def tests_vs_kmeans(results, metrics=("dev_train", "dev_test", "di_ratio", "auc")):
    """Each method vs k-means, per k, seeds as pairs; Holm over all tests."""
    clus = results[results["method"] != "portfolio"]
    rows = []
    for k in sorted(clus["k"].unique()):
        base = clus[(clus["method"] == "kmeans") & (clus["k"] == k)].set_index("seed")
        for name in clus["method"].unique():
            if name == "kmeans":
                continue
            m = clus[(clus["method"] == name) & (clus["k"] == k)].set_index("seed")
            common = base.index.intersection(m.index)
            for metric in metrics:
                diff = (m.loc[common, metric] - base.loc[common, metric]).dropna()
                rows.append({"k": k, "method": name, "metric": metric, "mean_diff": diff.mean(),
                             "p_raw": _wilcoxon_p(diff), "n_seeds": len(diff)})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = holm(tests["p_raw"])
    tests["significant"] = tests["p_holm"] < 0.05
    return tests


def p_grid(tests):
    """Holm-adjusted p-values: rows = method and metric, columns = k."""
    return tests.pivot_table(index=["method", "metric"], columns="k", values="p_holm")


def transfer_table(results, min_gain=0.01):
    """Per method: PoF, training and deployment gain vs k-means, risk separation, transfer ratio."""
    clus = results[results["method"] != "portfolio"]
    base = clus[clus["method"] == "kmeans"].set_index(["seed", "k"])
    rows = []
    for name in clus["method"].unique():
        if name == "kmeans":
            continue
        m = clus[clus["method"] == name].set_index(["seed", "k"])
        common = base.index.intersection(m.index)
        g_tr = (base.loc[common, "dev_train"] - m.loc[common, "dev_train"]).mean()
        g_te = (base.loc[common, "dev_test"] - m.loc[common, "dev_test"]).mean()
        rows.append({"method": name, "pof": m.loc[common, "pof"].mean(),
                     "gain_train": g_tr, "gain_test": g_te,
                     "risk_auc_test": m.loc[common, "risk_auc_test"].mean(),
                     "transfer_ratio": g_te / g_tr if g_tr > min_gain else np.nan,
                     "excess_dev_test": m.loc[common, "dev_test_excess"].mean()})
    rows.append({"method": "kmeans", "pof": 1.0, "gain_train": 0.0, "gain_test": 0.0,
                 "risk_auc_test": base["risk_auc_test"].mean(), "transfer_ratio": np.nan,
                 "excess_dev_test": base["dev_test_excess"].mean()})
    return pd.DataFrame(rows)


def head_to_head(results, pairs, metric="dev_test", lower_is_better=True):
    """Paired tests between methods on values averaged over k per seed; Holm over the pairs."""
    clus = results[results["method"] != "portfolio"]
    seed_avg = clus.groupby(["method", "seed"])[metric].mean().unstack(0)
    rows = []
    for a, b in pairs:
        diff = (seed_avg[a] - seed_avg[b]).dropna()
        better = (diff < 0).mean() if lower_is_better else (diff > 0).mean()
        rows.append({"method": a, "vs": b, "metric": metric, "mean_diff": diff.mean(),
                     "share_of_seeds_a_better": better, "p_raw": _wilcoxon_p(diff),
                     "n_seeds": len(diff)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_raw"])
    return out


def collapse_count(results, method, ref="kmeans", share=0.8):
    """Runs where `method` kept more than `share` of k-means' training deviation (e.g. VFC collapse)."""
    v = results[results["method"] == method].set_index(["seed", "k"])["dev_train"]
    r = results[results["method"] == ref].set_index(["seed", "k"])["dev_train"]
    common = v.index.intersection(r.index)
    return int((v[common] > share * r[common]).sum()), len(common)


# =============================================================================== 8. figures
def family(m):
    if m == "kmeans": return "k-means"
    if m.startswith("fair_assign"): return "fair assignment (post-processing)"
    if m.startswith("fair_iter"): return "iterative fair k-means"
    if m.startswith("socially"): return "socially fair k-means"
    if m.startswith("fca"): return "FCA"
    if m.startswith("vfc"): return "VFC"
    if m.startswith("sfc"): return "SFC (pre-processing)"
    if m.startswith("kmeans_select"): return "k-means fair selection"
    return m


def plot_transfer_gap(results, path="transfer_gap.png"):
    import matplotlib.pyplot as plt
    clus = results[results["method"] != "portfolio"]
    summ = clus.groupby("method")[["dev_train", "dev_test"]].mean()
    fig, ax = plt.subplots(figsize=(6, 6))
    for fam in sorted(set(family(m) for m in summ.index)):
        g = summ[[family(m) == fam for m in summ.index]]
        ax.scatter(g["dev_train"], g["dev_test"], s=50, label=fam)
    lim = summ.max().max() * 1.1
    ax.plot([0, lim], [0, lim], "--", color="grey", lw=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Composition deviation, training applicants")
    ax.set_ylabel("Composition deviation, new applicants (test)")
    ax.set_title("Fairness achieved in training vs. kept at deployment")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.show()


def plot_fairness_usefulness(results, path="fairness_vs_usefulness.png",
                             label=("kmeans", "fca_e0.0_mean", "sfc_1_5", "sfc_2_9"), group_name="Age"):
    import matplotlib.pyplot as plt
    clus = results[results["method"] != "portfolio"]
    summ = clus.groupby("method")[["dev_test_excess", "risk_auc_test", "pof"]].mean()
    summ["family"] = [family(m) for m in summ.index]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for fam, g in summ.groupby("family"):
        ax.scatter(g["dev_test_excess"], g["risk_auc_test"], s=55, label=fam)
    offsets = [(6, -16), (6, 8), (-70, 8), (-70, -16)]          # alternate so nearby labels do not overlap
    for i, name in enumerate([n for n in label if n in summ.index]):
        r = summ.loc[name]
        ax.annotate(f"{name}\nPoF {r['pof']:.2f}", (r["dev_test_excess"], r["risk_auc_test"]),
                    textcoords="offset points", xytext=offsets[i % len(offsets)], fontsize=8,
                    arrowprops=dict(arrowstyle="-", color="grey", lw=0.5))
    ax.axhline(0.5, ls="--", color="grey", lw=1)
    ax.text(summ["dev_test_excess"].max(), 0.502, "no credit information", color="grey",
            ha="left", va="bottom", fontsize=8)
    ax.invert_xaxis()
    ax.set_ylim(0.49, max(0.59, summ["risk_auc_test"].max() + 0.01))
    ax.set_xlabel(f"{group_name} imbalance for new applicants, beyond chance (lower = fairer \u2192)")
    ax.set_ylabel("Risk separation of the segments (test AUC)")
    ax.set_title("Fair at deployment vs. still useful for credit")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.show()


# =============================================================================== 9. approval-gap decomposition
def gap_parts(approved, s, labels):
    """
    Split the approval gap (rate of group 1 minus rate of group 0) into a between-segment part
    (groups sit in segments with different approval rates) and a within-segment part (groups are
    approved at different rates inside the same segment). Symmetric (order-free) version:
        between = sum_j (pi1_j - pi0_j) * (a1_j + a0_j) / 2
        within  = sum_j (pi1_j + pi0_j) / 2 * (a1_j - a0_j)
    pi_g_j = share of group g that is in segment j; a_g_j = approval rate of group g in segment j.
    between + within equals the gap exactly. A group absent from a segment gets that segment's
    overall rate, which leaves the identity exact (its weight is zero where it matters).
    """
    g1, g0 = s == 1, s == 0
    between = within = 0.0
    for j in np.unique(labels):
        m = labels == j
        p1, p0 = (m & g1).sum() / g1.sum(), (m & g0).sum() / g0.sum()
        aj = approved[m].mean()
        a1 = approved[m & g1].mean() if (m & g1).any() else aj
        a0 = approved[m & g0].mean() if (m & g0).any() else aj
        between += (p1 - p0) * (a1 + a0) / 2
        within += (p1 + p0) / 2 * (a1 - a0)
    return approved[g1].mean() - approved[g0].mean(), between, within


def gap_decomposition(X, s, y, amount, seeds, ks, methods, accept_rate=0.7):
    """
    Re-runs k-means and the given (cheap) methods on the benchmark's splits, rebuilds the Track B
    scorecards and approvals exactly as run_once does, and splits each approval gap into between- and
    within-segment parts. Also returns dev_test and all decision metrics (including the newer ppd, ped,
    abroca); dev_test, di_ratio, eq_odds_diff and auc must match the saved results.
    The portfolio row (one scorecard, no segments) has between = 0 by definition.
    """
    rows = []
    for seed in seeds:
        sp = make_split(X, s, y, amount, seed)
        Xtr, Xte, s_tr, s_te = sp["X_train"], sp["X_test"], sp["s_train"], sp["s_test"]
        y_tr, y_te = sp["y_train"], sp["y_test"]
        portfolio = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, y_tr)

        def approvals(p):
            order = np.argsort(p, kind="stable")
            a = np.zeros(len(p), dtype=float)
            a[order[: int(round(accept_rate * len(p)))]] = 1.0
            return a

        p_port = portfolio.predict_proba(Xte)[:, 1]
        gap, _, _ = gap_parts(approvals(p_port), s_te, np.zeros(len(s_te), dtype=int))
        rows.append({"seed": seed, "k": 0, "method": "portfolio", "gap": gap, "between": 0.0, "within": gap,
                     **decision_metrics(y_te, p_port, s_te, sp["amount_test"], accept_rate)})
        for k in ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xtr)
            cands = {"kmeans": (km.labels_, km.predict(Xte))}
            for name, fn in methods:
                res = fn(Xtr, s_tr, k, seed, km.cluster_centers_)
                cands[name] = (res[0], sq_dists(Xte, res[1]).argmin(axis=1))
            for name, (lab_tr, lab_te) in cands.items():
                models = fit_segment_models(Xtr, y_tr, lab_tr)
                p = predict_segments(models, portfolio, Xte, lab_te)
                gap, between, within = gap_parts(approvals(p), s_te, lab_te)
                rows.append({"seed": seed, "k": k, "method": name, "gap": gap, "between": between, "within": within,
                             "dev_test": composition_metrics(lab_te, s_te)["weighted_dev"],
                             **decision_metrics(y_te, p, s_te, sp["amount_test"], accept_rate)})
        print(f"seed {seed} done")
    return pd.DataFrame(rows)


def plot_cost_fairness(results_by_name, path="cost_vs_fairness.png", label=("fca_e0.0_mean", "kmeans_select_t0.02",
                       "fair_assign_d0.05", "sfc_2_9", "sfc_1_7", "sfc_1_8", "vfc_l300", "vfc_l10000", "vfc_l15000")):
    """
    One panel per dataset: x = extra clustering cost vs k-means in % ((PoF - 1) * 100, symmetric log
    scale: linear between -1% and 1%, logarithmic beyond, so SFC's 10-20% does not squash the rest),
    y = composition deviation.
    Each method is drawn twice, open marker = training applicants, filled marker = new applicants,
    joined by a line, so the vertical line is the deployment gap. Dashed line = chance-level floor.
    results_by_name: dict like {"South German": german, "Taiwan": taiwan_age, "PAKDD": pakdd_age}.
    """
    import matplotlib.pyplot as plt
    n = len(results_by_name)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6), squeeze=False)
    colours = {}
    for ax, (title, res) in zip(axes[0], results_by_name.items()):
        clus = res[(res["method"] != "portfolio") & res["method"].notna()]
        summ = clus.groupby("method")[["pof", "dev_train", "dev_test", "dev_floor"]].mean()
        summ["family"] = [family(m) for m in summ.index]
        summ["x"] = (summ["pof"] - 1) * 100
        for fam in sorted(summ["family"].unique()):
            colours.setdefault(fam, f"C{len(colours) % 10}")
        for m, r in summ.iterrows():
            c = colours[r["family"]]
            ax.plot([r["x"], r["x"]], [r["dev_train"], r["dev_test"]], color=c, lw=1, alpha=0.6)
            ax.scatter(r["x"], r["dev_train"], facecolors="none", edgecolors=c, s=40)
            ax.scatter(r["x"], r["dev_test"], color=c, s=40)
            if m in label:
                ax.annotate(m, (r["x"], r["dev_test"]), textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax.axhline(summ["dev_floor"].mean(), ls="--", color="grey", lw=1)
        ax.set_xscale("symlog", linthresh=1.0)
        lo, hi = summ["x"].min(), summ["x"].max()
        ticks = [t_ for t_ in (-1, -0.5, 0, 0.5, 1, 2, 5, 10, 20, 50) if lo - 0.6 <= t_ <= hi * 1.5 + 0.6]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t_:g}" for t_ in ticks])
        ax.set_xlim(lo - 0.3, hi * 1.3 + 0.3)
        ax.set_title(title)
        ax.set_xlabel("Extra clustering cost vs k-means (%; linear to 1%, log beyond)")
        ax.set_ylabel("Composition deviation (lower = more balanced)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in colours.items()]
    handles += [plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", color="k", label="training applicants"),
                plt.Line2D([], [], marker="o", ls="", color="k", label="new applicants"),
                plt.Line2D([], [], ls="--", color="grey", label="chance level")]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Price of fairness and the deployment gap")
    plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.show()


def _display_names(methods):
    """Readable, dataset-independent row labels (VFC lambda and SFC p/q differ per dataset)."""
    names = {"kmeans": "k-means", "socially_fair": "Socially fair k-means",
             "fair_iter_d0.1": "Iterative fair k-means (delta 0.1)",
             "fca_e0.0_mean": "FCA (epsilon 0)", "fca_e0.05_mean": "FCA (epsilon 0.05)",
             "kmeans_select_t0": "Cheapest of 50 starts (control)",
             "kmeans_select_t0.005": "Fair selection (tol 0.005)", "kmeans_select_t0.02": "Fair selection (tol 0.02)"}
    for m in methods:
        if m.startswith("fair_assign_d"):
            names[m] = f"Fair assignment (delta {m.split('_d')[1]})"
    vfc = sorted([m for m in methods if m.startswith("vfc_l")], key=lambda m: float(m[5:]))
    for m, tag in zip(vfc, ["weak", "strong"] if len(vfc) == 2 else [m[4:] for m in vfc]):
        names[m] = f"VFC ({tag} lambda)"
    sfc = sorted([m for m in methods if m.startswith("sfc_")], key=lambda m: int(m.split("_")[1]) / int(m.split("_")[2]))
    for m, tag in zip(sfc, ["loose", "strict"] if len(sfc) == 2 else [m[4:] for m in sfc]):
        names[m] = f"SFC ({tag} p/q)"
    return {m: names.get(m, m) for m in methods}


def plot_deployment_dumbbell(results_by_name, path="deployment_dumbbell.png", full=False):
    """
    One panel per dataset, one row per method. Open dot = composition deviation for training applicants,
    filled dot = for new applicants; the bar between them is the deployment gap. Dashed line = chance
    level. Right-hand text = extra clustering cost vs k-means. full=False shows one setting per family.
    """
    import matplotlib.pyplot as plt
    core = ["kmeans", "socially_fair", "fair_assign_d0.3", "fair_assign_d0.05", "fair_iter_d0.1",
            "fca_e0.0_mean", "VFC_STRONG", "SFC_STRICT", "kmeans_select_t0.02"]
    n = len(results_by_name)
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 5.6), squeeze=False, sharey=True)
    order_labels = None
    for ax, (title, res) in zip(axes[0], results_by_name.items()):
        clus = res[(res["method"] != "portfolio") & res["method"].notna()]
        summ = clus.groupby("method")[["pof", "dev_train", "dev_test", "dev_floor"]].mean()
        names = _display_names(list(summ.index))
        if full:
            keep = list(summ.index)
        else:
            vfc = sorted([m for m in summ.index if m.startswith("vfc_l")], key=lambda m: float(m[5:]))
            sfc = sorted([m for m in summ.index if m.startswith("sfc_")],
                         key=lambda m: int(m.split("_")[1]) / int(m.split("_")[2]))
            swap = {"VFC_STRONG": vfc[-1] if vfc else None, "SFC_STRICT": sfc[-1] if sfc else None}
            keep = [swap.get(m, m) for m in core]
            keep = [m for m in keep if m in summ.index]
        rows = summ.loc[keep]
        labels = [names[m] for m in keep]
        if order_labels is None:
            order_labels = labels
        y = np.arange(len(rows))[::-1]
        for yi, (m, r) in zip(y, rows.iterrows()):
            accent = m.startswith("kmeans_select") and m != "kmeans_select_t0"
            col = "C0" if accent else "0.35"
            ax.plot([r["dev_train"], r["dev_test"]], [yi, yi], color=col, lw=2.2 if accent else 1.6, alpha=0.8)
            ax.scatter(r["dev_train"], yi, s=55, facecolors="white", edgecolors=col, linewidths=1.6, zorder=3)
            ax.scatter(r["dev_test"], yi, s=55, color=col, zorder=3)
        ax.axvline(rows["dev_floor"].mean(), ls="--", color="0.5", lw=1)
        xmax = max(rows["dev_train"].max(), rows["dev_test"].max())
        for yi, (m, r) in zip(y, rows.iterrows()):
            ax.text(xmax * 1.12, yi, f"{(r['pof'] - 1) * 100:+.1f}%", va="center", fontsize=8, color="0.3")
        ax.set_xlim(0, xmax * 1.32)
        ax.text(xmax * 1.12, len(rows) - 0.35, "cost", fontsize=8, color="0.3")
        ax.set_yticks(y); ax.set_yticklabels(labels if ax is axes[0][0] else labels)
        ax.set_title(title)
        ax.set_xlabel("Composition deviation (0 = perfectly balanced)")
        ax.grid(axis="x", color="0.92")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="0.35", label="training applicants"),
               plt.Line2D([], [], marker="o", ls="", color="0.35", label="new applicants"),
               plt.Line2D([], [], ls="--", color="0.5", label="chance level"),
               plt.Line2D([], [], color="C0", lw=2.2, label="fair selection")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Balance on training data vs for new applicants (bar = deployment gap)")
    plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.show()


def gains_table(results_by_name, per_dataset=False):
    """
    Average percentage gains of each fair clustering method relative to k-means (the unconstrained
    model), in the style of Kozodoi et al. (2022, Table 5). Positive = better than k-means, except
    'Cost' (extra clustering cost, lower is better). Per dataset: means over k and splits first,
    then the % change; the overall table averages the datasets with equal weight.
      Cost              (PoF - 1) * 100
      Train balance     reduction of dev_train vs k-means, %
      Deploy balance    reduction of dev_test vs k-means, %
      Segment info      change in segments' risk AUC above chance, (AUC - 0.5) vs k-means', %
      Scorecard AUC     change in decision AUC, %
      Profit            change in profit per applicant, % of |k-means profit|
      Independence      reduction of |1 - disparate impact ratio|, %
      Separation        reduction of the equalised-odds gap, %
    """
    cols = ["pof", "dev_train", "dev_test", "risk_auc_test", "auc", "profit_per_applicant", "di_ratio", "eq_odds_diff"]
    category = {"fair assignment (post-processing)": "Post-processing", "SFC (pre-processing)": "Pre-processing",
                "k-means fair selection": "Model selection"}
    out = []
    for dname, res in results_by_name.items():
        clus = res[(res["method"] != "portfolio") & res["method"].notna()]
        summ = clus.groupby("method")[cols].mean()
        km = summ.loc["kmeans"]
        names = _display_names(list(summ.index))
        for m, r in summ.drop(index="kmeans").iterrows():
            red = lambda a, b: (a - b) / a * 100 if a != 0 else np.nan
            out.append({"dataset": dname, "category": category.get(family(m), "In-processing"),
                        "method": names[m],
                        "Cost": (r["pof"] - 1) * 100,
                        "Train balance": red(km["dev_train"], r["dev_train"]),
                        "Deploy balance": red(km["dev_test"], r["dev_test"]),
                        "Segment info": ((r["risk_auc_test"] - 0.5) / (km["risk_auc_test"] - 0.5) - 1) * 100,
                        "Scorecard AUC": (r["auc"] - km["auc"]) / km["auc"] * 100,
                        "Profit": (r["profit_per_applicant"] - km["profit_per_applicant"])
                                  / abs(km["profit_per_applicant"]) * 100,
                        "Independence": red(abs(1 - km["di_ratio"]), abs(1 - r["di_ratio"])),
                        "Separation": red(km["eq_odds_diff"], r["eq_odds_diff"])})
    long = pd.DataFrame(out)
    if per_dataset:
        return long.set_index(["dataset", "category", "method"]).round(1)
    order = ["Post-processing", "In-processing", "Pre-processing", "Model selection"]
    tab = long.drop(columns="dataset").groupby(["category", "method"], sort=False).mean()
    tab = tab.reindex(sorted(tab.index, key=lambda i: (order.index(i[0]), i[1])))
    avg = tab[tab.index.get_level_values(0) != "Model selection"].mean().to_frame().T
    avg.index = pd.MultiIndex.from_tuples([("Average", "published methods")])
    return pd.concat([tab, avg]).round(1)
