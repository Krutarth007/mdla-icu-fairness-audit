"""
mdla_audit.core
===============

Reusable functions for the Missingness Demographic Leakage Audit (MDLA).

The audit asks four questions of a clinical prediction model before it is
switched on:

  Step 1  Who was measured?            (testing rates by group, crude and adjusted)
  Step 2  Does absence predict group?  (leakage AUROC, permutation null, conditional leakage)
  Step 3  Which measurements?          (indicator-level associations with FDR control)
  Step 4  Does the model behave differently when it can see absence?
          4D developer form: paired retraining with and without access to absence
          4L deployer form : query-only probe of a fitted (possibly vendor) model

All functions are dataset-agnostic: they take arrays or data frames of binary
missingness indicators, group labels, outcomes and predicted risks.

Licence: MIT.
"""
from __future__ import annotations

import math
import warnings
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from scipy.special import logit as _sp_logit

EPS = 1e-6

__all__ = [
    "clip_p", "logit", "fast_auc", "ece", "ici", "calibration_slope_citl",
    "binary_metrics", "newcombe_diff", "bh_fdr", "cramers_v",
    "rates_by_group", "crude_differences", "adjusted_differences",
    "lpm_fixed_effects", "indicator_associations", "leakage_audit",
    "subgroup_performance", "compare_paired", "classify_margin",
    "missingness_probe", "platt_fit", "platt_apply", "group_platt_fit",
    "group_platt_apply", "partial_pool_fit", "isotonic_fit", "temperature_fit",
    "dl_meta", "MDLAPreprocessor", "decision_from_checks",
]


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
def clip_p(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def logit(p) -> np.ndarray:
    return _sp_logit(clip_p(p))


def fast_auc(y, s) -> float:
    """Rank-based AUROC (Mann-Whitney), tie-aware. Returns nan if one class."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _newton_logit(X, y, offset=None, max_iter=100, tol=1e-8, ridge=1e-8,
                  cluster=None):
    """Small, fast Newton-Raphson logistic regression.

    Returns (beta, cov, converged). cov is model-based or cluster-robust.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = X.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    beta = np.zeros(k)
    converged = False
    H = np.eye(k)
    for _ in range(max_iter):
        eta = X @ beta + off
        mu = expit(eta)
        w = np.clip(mu * (1 - mu), 1e-10, None)
        g = X.T @ (y - mu) - ridge * beta
        H = (X * w[:, None]).T @ X + ridge * np.eye(k)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        # damping for stability
        smax = np.max(np.abs(step)) if step.size else 0.0
        if smax > 5:
            step = step * (5.0 / smax)
        beta = beta + step
        if smax < tol:
            converged = True
            break
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        Hinv = np.linalg.pinv(H)
    if cluster is None:
        cov = Hinv
    else:
        mu = expit(X @ beta + off)
        sc = X * (y - mu)[:, None]
        cl = pd.Series(np.asarray(cluster))
        S = pd.DataFrame(sc).groupby(cl.values).sum().values
        G = S.shape[0]
        meat = S.T @ S
        adj = G / max(G - 1, 1)
        cov = adj * Hinv @ meat @ Hinv
    return beta, cov, converged


# ---------------------------------------------------------------------------
# Calibration and discrimination
# ---------------------------------------------------------------------------
def ece(y, p, n_bins: int = 10, strategy: str = "uniform") -> float:
    """Expected calibration error with equal-width (default) or quantile bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.size == 0:
        return float("nan")
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        if edges.size < 2:
            return float(abs(y.mean() - p.mean()))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    cnt = np.bincount(idx, minlength=len(edges) - 1)
    sy = np.bincount(idx, weights=y, minlength=len(edges) - 1)
    sp = np.bincount(idx, weights=p, minlength=len(edges) - 1)
    m = cnt > 0
    return float(np.sum(np.abs(sy[m] - sp[m])) / y.size)


def ici(y, p, max_n: int = 20000, seed: int = 0) -> float:
    """Integrated calibration index (Austin and Steyerberg 2019) via LOWESS."""
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
    except Exception:  # pragma: no cover
        return float("nan")
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.size > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(y.size, max_n, replace=False)
        y, p = y[idx], p[idx]
    if y.size < 20 or y.min() == y.max():
        return float("nan")
    fit = lowess(y, p, frac=2.0 / 3.0, it=0, delta=0.005, return_sorted=False)
    return float(np.mean(np.abs(np.clip(fit, 0, 1) - p)))


def calibration_slope_citl(y, p):
    """Calibration slope and calibration-in-the-large (intercept with slope fixed at 1)."""
    y = np.asarray(y, dtype=float)
    lp = logit(p)
    if y.size < 10 or y.min() == y.max():
        return float("nan"), float("nan")
    b, _, ok1 = _newton_logit(np.column_stack([np.ones_like(lp), lp]), y)
    a, _, ok2 = _newton_logit(np.ones((lp.size, 1)), y, offset=lp)
    slope = float(b[1]) if ok1 else float("nan")
    citl = float(a[0]) if ok2 else float("nan")
    return slope, citl


def binary_metrics(y, p, thr: float, with_slope: bool = True, with_ici: bool = False) -> dict:
    """Discrimination, calibration and operating characteristics at a threshold."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = y.size
    ev = int(y.sum())
    flag = p >= thr
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    tn = int(np.sum(~flag & (y == 0)))
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    out = dict(
        n=n, events=ev, prevalence=ev / n if n else float("nan"),
        auroc=fast_auc(y, p),
        auprc=float(average_precision_score(y, p)) if 0 < ev < n else float("nan"),
        brier=float(np.mean((p - y) ** 2)) if n else float("nan"),
        ece=ece(y, p), oe=(ev / p.sum()) if p.sum() > 0 else float("nan"),
        mean_pred=float(p.mean()) if n else float("nan"),
        sens=sens, spec=spec, ppv=ppv, npv=npv,
        flag_rate=float(flag.mean()) if n else float("nan"),
        nne=(1.0 / ppv) if ppv and ppv > 0 else float("nan"),
        missed_per_100=100 * (1 - sens) if not math.isnan(sens) else float("nan"),
    )
    if with_slope:
        out["slope"], out["citl"] = calibration_slope_citl(y, p)
    if with_ici:
        out["ici"] = ici(y, p)
    return out


# ---------------------------------------------------------------------------
# Small-sample-safe interval helpers
# ---------------------------------------------------------------------------
def _wilson(x, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    ph = x / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def newcombe_diff(x1, n1, x0, n0, z=1.959964):
    """Newcombe hybrid score interval for p1 - p0 (method 10). Returns diff, lo, hi."""
    if n1 == 0 or n0 == 0:
        return float("nan"), float("nan"), float("nan")
    p1, p0 = x1 / n1, x0 / n0
    l1, u1 = _wilson(x1, n1, z)
    l0, u0 = _wilson(x0, n0, z)
    d = p1 - p0
    lo = d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return d, lo, hi


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def cramers_v(table: np.ndarray):
    """Cramer's V and its bias-corrected version (Bergsma 2013)."""
    table = np.asarray(table, dtype=float)
    n = table.sum()
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    r, k = table.shape
    phi2 = chi2 / n
    v = math.sqrt(phi2 / max(min(k - 1, r - 1), 1))
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    denom = max(min(kc - 1, rc - 1), 1e-12)
    vc = math.sqrt(phi2c / denom)
    return dict(chi2=chi2, dof=dof, p=p, v=v, v_corrected=vc)


# ---------------------------------------------------------------------------
# Step 1: who was measured?
# ---------------------------------------------------------------------------
def rates_by_group(ind: pd.DataFrame, groups, order: Optional[Sequence] = None) -> pd.DataFrame:
    """Percentage missing for each indicator column, overall and by group."""
    g = pd.Series(np.asarray(groups), index=ind.index)
    order = list(order) if order is not None else sorted(g.dropna().unique())
    out = pd.DataFrame({"Overall": ind.mean() * 100})
    for lev in order:
        m = (g == lev).values
        out[lev] = ind.loc[m].mean() * 100 if m.any() else np.nan
    out.loc["n", :] = [len(ind)] + [int((g == lev).sum()) for lev in order]
    return out


def crude_differences(ind: pd.DataFrame, groups, ref, comparators: Sequence) -> pd.DataFrame:
    """Crude percentage-point differences in missingness (comparator minus reference)."""
    g = np.asarray(groups)
    rows = []
    m0 = g == ref
    n0 = int(m0.sum())
    for col in ind.columns:
        x = ind[col].values.astype(int)
        x0 = int(x[m0].sum())
        for lev in comparators:
            m1 = g == lev
            n1 = int(m1.sum())
            d, lo, hi = newcombe_diff(int(x[m1].sum()), n1, x0, n0)
            rows.append(dict(indicator=col, group=lev, ref=ref, n_group=n1, n_ref=n0,
                             pct_group=100 * x[m1].mean() if n1 else np.nan,
                             pct_ref=100 * x0 / n0 if n0 else np.nan,
                             diff_pp=100 * d, lo_pp=100 * lo, hi_pp=100 * hi))
    return pd.DataFrame(rows)


def _design(df: pd.DataFrame, exposure: str, ref, levels: Sequence,
            categorical: Sequence[str], numeric: Sequence[str], min_level_n: int = 30):
    """Build a dense design matrix with exposure dummies first."""
    d = df.copy()
    cols = [np.ones(len(d))]
    names = ["const"]
    ex = d[exposure].astype(object).values
    for lev in levels:
        cols.append((ex == lev).astype(float))
        names.append(f"{exposure}={lev}")
    for c in categorical:
        s = d[c].astype(object).where(d[c].notna(), "Missing").astype(str)
        vc = s.value_counts()
        rare = vc[vc < min_level_n].index
        s = s.where(~s.isin(rare), "Other(rare)")
        cats = s.value_counts().index.tolist()  # most frequent first = reference
        for lev in cats[1:]:
            v = (s == lev).astype(float).values
            if v.sum() >= min_level_n and v.sum() <= len(v) - min_level_n:
                cols.append(v)
                names.append(f"{c}={lev}")
    for c in numeric:
        v = pd.to_numeric(d[c], errors="coerce").astype(float)
        v = v.fillna(v.median())
        sd = v.std()
        if sd and sd > 0:
            cols.append(((v - v.mean()) / sd).values)
            names.append(c)
    X = np.column_stack(cols)
    return X, names


def adjusted_differences(df: pd.DataFrame, outcome: str, exposure: str, ref, levels: Sequence,
                         categorical: Sequence[str] = (), numeric: Sequence[str] = (),
                         cluster: Optional[str] = None, min_rate: float = 0.005,
                         tier: str = "") -> pd.DataFrame:
    """Adjusted percentage-point differences by g-computation from a logistic model.

    The model is logit P(outcome=1) = exposure dummies + covariates. Average
    marginal differences (comparator minus reference) are standardised to the
    covariate distribution of the whole sample, with delta-method standard
    errors (cluster-robust when ``cluster`` is given). If the logistic fit fails
    to converge, a linear probability model is used and flagged.
    """
    sub = df[df[exposure].isin([ref] + list(levels))].copy()
    y = sub[outcome].astype(float).values
    rate = y.mean() if y.size else np.nan
    base = dict(outcome=outcome, exposure=exposure, ref=ref, tier=tier, n=len(sub),
                outcome_rate=rate)
    if y.size == 0 or rate < min_rate or rate > 1 - min_rate:
        return pd.DataFrame([dict(base, group=lev, method="not modelled (rare)") for lev in levels])
    X, names = _design(sub, exposure, ref, levels, categorical, numeric)
    cl = sub[cluster].values if cluster else None
    beta, cov, ok = _newton_logit(X, y, cluster=cl)
    rows = []
    k_ = len(levels)
    se_ex = np.sqrt(np.clip(np.diag(cov)[1:1 + k_], 0, None)) if np.all(np.isfinite(cov)) else np.array([np.inf])
    stable = bool(ok and np.all(np.isfinite(beta)) and np.max(np.abs(beta)) < 25 and np.all(se_ex < 10))
    if stable:
        k = len(levels)
        Xr = X.copy()
        Xr[:, 1:1 + k] = 0.0
        pr = expit(Xr @ beta)
        gr = ((pr * (1 - pr))[:, None] * Xr).mean(axis=0)
        for j, lev in enumerate(levels):
            Xg = Xr.copy()
            Xg[:, 1 + j] = 1.0
            pg = expit(Xg @ beta)
            gg = ((pg * (1 - pg))[:, None] * Xg).mean(axis=0)
            ame = float(np.mean(pg - pr))
            grad = gg - gr
            se = float(np.sqrt(max(grad @ cov @ grad, 0)))
            b = beta[1 + j]
            seb = float(np.sqrt(max(cov[1 + j, 1 + j], 0)))
            z = ame / se if se > 0 else np.nan
            rows.append(dict(base, group=lev, method="logit g-computation",
                             diff_pp=100 * ame, lo_pp=100 * (ame - 1.96 * se),
                             hi_pp=100 * (ame + 1.96 * se),
                             p=2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan,
                             odds_ratio=float(np.exp(np.clip(b, -50, 50))),
                             or_lo=float(np.exp(np.clip(b - 1.96 * seb, -50, 50))),
                             or_hi=float(np.exp(np.clip(b + 1.96 * seb, -50, 50))), n_covariates=X.shape[1] - 1 - k))
        return pd.DataFrame(rows)
    # fallback: linear probability model
    bl, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ bl
    XtX_inv = np.linalg.pinv(X.T @ X)
    if cl is None:
        meat = (X * (resid ** 2)[:, None]).T @ X
        adj = len(y) / max(len(y) - X.shape[1], 1)
    else:
        S = pd.DataFrame(X * resid[:, None]).groupby(np.asarray(cl)).sum().values
        meat = S.T @ S
        G = S.shape[0]
        adj = G / max(G - 1, 1)
    cov = adj * XtX_inv @ meat @ XtX_inv
    for j, lev in enumerate(levels):
        b = bl[1 + j]
        se = float(np.sqrt(max(cov[1 + j, 1 + j], 0)))
        rows.append(dict(base, group=lev, method="linear probability (fallback)",
                         diff_pp=100 * b, lo_pp=100 * (b - 1.96 * se), hi_pp=100 * (b + 1.96 * se),
                         p=2 * stats.norm.sf(abs(b / se)) if se > 0 else np.nan,
                         n_covariates=X.shape[1] - 1 - len(levels)))
    return pd.DataFrame(rows)


def lpm_fixed_effects(df: pd.DataFrame, outcome: str, exposure: str, ref, levels: Sequence,
                      fe: str, categorical: Sequence[str] = (), numeric: Sequence[str] = (),
                      cluster: Optional[str] = None, tier: str = "within-FE") -> pd.DataFrame:
    """Within-cluster (fixed-effects) linear probability model.

    Gives the percentage-point difference between exposure levels among
    patients treated in the same unit of ``fe`` (for example the same hospital).
    """
    sub = df[df[exposure].isin([ref] + list(levels))].copy()
    y = sub[outcome].astype(float).values
    X, names = _design(sub, exposure, ref, levels, categorical, numeric)
    X = X[:, 1:]  # drop constant; absorbed by FE
    f = sub[fe].values
    Xd = X - pd.DataFrame(X).groupby(f).transform("mean").values
    yd = y - pd.Series(y).groupby(f).transform("mean").values
    keep = np.std(Xd, axis=0) > 1e-12
    Xd = Xd[:, keep]
    lev_pos = [i for i, k in enumerate(keep[:len(levels)]) if k]
    b, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    resid = yd - Xd @ b
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    cl = sub[cluster].values if cluster else f
    S = pd.DataFrame(Xd * resid[:, None]).groupby(np.asarray(cl)).sum().values
    G = S.shape[0]
    cov = (G / max(G - 1, 1)) * XtX_inv @ (S.T @ S) @ XtX_inv
    rows = []
    for j, lev in enumerate(levels):
        if j not in lev_pos:
            rows.append(dict(outcome=outcome, group=lev, ref=ref, tier=tier, method="within-FE LPM",
                             diff_pp=np.nan))
            continue
        jj = int(np.sum(keep[:j + 1])) - 1
        se = float(np.sqrt(max(cov[jj, jj], 0)))
        rows.append(dict(outcome=outcome, exposure=exposure, group=lev, ref=ref, tier=tier,
                         method="within-FE LPM", n=len(sub), outcome_rate=y.mean(),
                         diff_pp=100 * b[jj], lo_pp=100 * (b[jj] - 1.96 * se),
                         hi_pp=100 * (b[jj] + 1.96 * se),
                         p=2 * stats.norm.sf(abs(b[jj] / se)) if se > 0 else np.nan,
                         n_clusters=G))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 3: which measurements carry the signal?
# ---------------------------------------------------------------------------
def indicator_associations(ind: pd.DataFrame, groups, order: Sequence) -> pd.DataFrame:
    """Chi-square, Cramer's V (raw and bias-corrected), BH-FDR and Bonferroni per indicator."""
    g = np.asarray(groups)
    keep = np.isin(g, list(order))
    rows = []
    for col in ind.columns:
        x = ind[col].values[keep].astype(int)
        gg = g[keep]
        tab = pd.crosstab(x, gg).reindex(columns=list(order), fill_value=0)
        if tab.shape[0] < 2:
            rows.append(dict(indicator=col, testable=False))
            continue
        cv = cramers_v(tab.values)
        rates = (tab.loc[1] / tab.sum()) * 100 if 1 in tab.index else pd.Series(0, index=tab.columns)
        rows.append(dict(indicator=col, testable=True, chi2=cv["chi2"], dof=cv["dof"], p=cv["p"],
                         cramers_v=cv["v"], cramers_v_corrected=cv["v_corrected"],
                         range_pp=float(rates.max() - rates.min())))
    res = pd.DataFrame(rows)
    t = res["testable"].fillna(False).astype(bool)
    m = int(t.sum())
    res.loc[t, "q_bh"] = bh_fdr(res.loc[t, "p"].values)
    res.loc[t, "p_bonferroni"] = np.minimum(res.loc[t, "p"].values * m, 1.0)
    res["n_tests"] = m
    return res.sort_values("cramers_v", ascending=False, na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: does absence predict group membership?
# ---------------------------------------------------------------------------
def _make_clf(kind: str, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                              l2_regularization=1.0, early_stopping=False,
                                              random_state=seed)
    raise ValueError(kind)


def _oof_proba(X, y, K, kind, n_splits, seed):
    from sklearn.model_selection import StratifiedKFold
    P = np.zeros((len(y), K))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = _make_clf(kind, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X[tr], y[tr])
        pr = clf.predict_proba(X[te])
        cls = clf.classes_ if hasattr(clf, "classes_") else clf[-1].classes_
        P[np.ix_(te, cls.astype(int))] = pr
    return P


def _multi_summary(y, P, K, ref_idx, names):
    per = {names[k]: fast_auc(y == k, P[:, k]) for k in range(K)}
    macro = float(np.nanmean(list(per.values())))
    pair = {}
    if ref_idx is not None:
        for k in range(K):
            if k == ref_idx:
                continue
            m = (y == k) | (y == ref_idx)
            s = P[m, k] / np.clip(P[m, k] + P[m, ref_idx], 1e-12, None)
            pair[f"{names[k]} vs {names[ref_idx]}"] = fast_auc(y[m] == k, s)
    prior = np.bincount(y, minlength=K) / len(y)
    H = -np.sum(prior[prior > 0] * np.log2(prior[prior > 0]))
    ce = -np.mean(np.log2(np.clip(P[np.arange(len(y)), y], 1e-12, None)))
    return macro, per, pair, H, ce


def leakage_audit(X: np.ndarray, labels, classes: Sequence, context: Optional[np.ndarray] = None,
                  kind: str = "lr", n_splits: int = 5, n_repeats: int = 5, n_boot: int = 1000,
                  n_perm: int = 200, seed: int = 42, ref_class=None, lr_test: bool = True,
                  verbose: bool = False) -> dict:
    """Leakage of group membership from missingness indicators.

    Returns cross-validated macro one-versus-rest AUROC (mean over repeats and a
    patient-level bootstrap interval of the repeat-averaged out-of-fold
    predictions), per-class and pairwise AUROCs, an empirical permutation null
    and p-value, and the share of the entropy of group membership explained by
    the indicators (bits). When ``context`` is supplied, the incremental
    (conditional) leakage over context covariates is estimated with paired
    bootstrap intervals and an in-sample likelihood-ratio test.
    """
    lab = np.asarray(labels)
    keep = np.isin(lab, list(classes))
    names = list(classes)
    y = np.array([names.index(v) for v in lab[keep]])
    K = len(names)
    Xk = np.asarray(X, dtype=float)[keep]
    ref_idx = names.index(ref_class) if ref_class is not None else None
    rng = np.random.default_rng(seed)

    def run(Xm):
        Ps = [_oof_proba(Xm, y, K, kind, n_splits, seed + r) for r in range(n_repeats)]
        macros = [_multi_summary(y, P, K, ref_idx, names)[0] for P in Ps]
        Pbar = np.mean(Ps, axis=0)
        return Pbar, macros

    Pbar, macros = run(Xk)
    macro, per, pair, H, ce = _multi_summary(y, Pbar, K, ref_idx, names)
    out = dict(kind=kind, n=int(len(y)), classes=names,
               class_counts={names[k]: int((y == k).sum()) for k in range(K)},
               macro_auroc=float(np.mean(macros)), macro_auroc_repeat_sd=float(np.std(macros, ddof=1)) if len(macros) > 1 else 0.0,
               macro_auroc_pooled=macro, per_class=per, pairwise=pair,
               entropy_bits=float(H), info_bits=float(H - ce), info_share=float((H - ce) / H) if H > 0 else np.nan)
    # bootstrap interval on the pooled out-of-fold predictions (stratified by class)
    if n_boot:
        idx_by = [np.where(y == k)[0] for k in range(K)]
        bm, bper, bpair, binfo = [], {n: [] for n in names}, {k: [] for k in pair}, []
        for _ in range(n_boot):
            ii = np.concatenate([rng.choice(ix, ix.size, replace=True) for ix in idx_by])
            m_, pe_, pa_, H_, ce_ = _multi_summary(y[ii], Pbar[ii], K, ref_idx, names)
            bm.append(m_)
            binfo.append((H_ - ce_) / H_ if H_ > 0 else np.nan)
            for n_ in names:
                bper[n_].append(pe_[n_])
            for k_ in pair:
                bpair[k_].append(pa_[k_])
        out["macro_auroc_ci"] = tuple(np.nanpercentile(bm, [2.5, 97.5]))
        out["info_share_ci"] = tuple(np.nanpercentile(binfo, [2.5, 97.5]))
        out["per_class_ci"] = {n_: tuple(np.nanpercentile(v, [2.5, 97.5])) for n_, v in bper.items()}
        out["pairwise_ci"] = {k_: tuple(np.nanpercentile(v, [2.5, 97.5])) for k_, v in bpair.items()}
    # permutation null (single CV repeat per permutation)
    if n_perm:
        null = []
        for b in range(n_perm):
            yp = rng.permutation(y)
            P = _oof_proba(Xk, yp, K, kind, n_splits, seed + 1000 + b)
            null.append(_multi_summary(yp, P, K, ref_idx, names)[0])
        null = np.asarray(null)
        obs = out["macro_auroc"]
        out["perm_null"] = null
        out["perm_null_mean"] = float(null.mean())
        out["perm_null_q95"] = float(np.quantile(null, 0.95))
        out["perm_null_max"] = float(null.max())
        out["perm_p"] = float((1 + np.sum(null >= obs)) / (1 + n_perm))
    # conditional leakage over context
    if context is not None:
        C = np.asarray(context, dtype=float)[keep]
        Pc, macros_c = run(C)
        Pf, macros_f = run(np.column_stack([C, Xk]))
        mc, *_ , Hc, cec = _multi_summary(y, Pc, K, ref_idx, names)
        mf, *_ , Hf, cef = _multi_summary(y, Pf, K, ref_idx, names)
        out.update(context_auroc=float(np.mean(macros_c)), full_auroc=float(np.mean(macros_f)),
                   delta_auroc=float(np.mean(macros_f) - np.mean(macros_c)),
                   context_info_share=float((Hc - cec) / Hc), full_info_share=float((Hf - cef) / Hf),
                   delta_info_share=float(((Hf - cef) - (Hc - cec)) / Hf))
        if n_boot:
            idx_by = [np.where(y == k)[0] for k in range(K)]
            dd, di = [], []
            for _ in range(n_boot):
                ii = np.concatenate([rng.choice(ix, ix.size, replace=True) for ix in idx_by])
                a = _multi_summary(y[ii], Pc[ii], K, ref_idx, names)
                bfull = _multi_summary(y[ii], Pf[ii], K, ref_idx, names)
                dd.append(bfull[0] - a[0])
                di.append(((bfull[3] - bfull[4]) - (a[3] - a[4])) / bfull[3])
            out["delta_auroc_ci"] = tuple(np.nanpercentile(dd, [2.5, 97.5]))
            out["delta_info_share_ci"] = tuple(np.nanpercentile(di, [2.5, 97.5]))
        if lr_test:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            def ll(Xm):
                Xs = StandardScaler().fit_transform(Xm)
                Xs = Xs[:, np.std(Xs, axis=0) > 0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = LogisticRegression(C=1e6, max_iter=5000).fit(Xs, y)
                P = m.predict_proba(Xs)
                return float(np.sum(np.log(np.clip(P[np.arange(len(y)), y], 1e-15, None)))), Xs.shape[1]
            llc, kc = ll(C)
            llf, kf = ll(np.column_stack([C, Xk]))
            stat = max(2 * (llf - llc), 0.0)
            dfree = max((kf - kc) * (K - 1), 1)
            out.update(lr_stat=stat, lr_df=dfree, lr_p=float(stats.chi2.sf(stat, dfree)))
    return out


# ---------------------------------------------------------------------------
# Subgroup performance and Step 4 paired comparisons
# ---------------------------------------------------------------------------
def _group_stats(y, p, thr, idx_groups, metrics):
    res = {}
    for g, ix in idx_groups.items():
        yy, pp = y[ix], p[ix]
        f = pp >= thr
        d = {}
        n1 = yy.sum()
        n0 = yy.size - n1
        if "auroc" in metrics:
            d["auroc"] = fast_auc(yy, pp)
        if "sens" in metrics:
            d["sens"] = (f & (yy == 1)).sum() / n1 if n1 else np.nan
        if "spec" in metrics:
            d["spec"] = (~f & (yy == 0)).sum() / n0 if n0 else np.nan
        if "ppv" in metrics:
            d["ppv"] = (f & (yy == 1)).sum() / f.sum() if f.sum() else np.nan
        if "flag_rate" in metrics:
            d["flag_rate"] = f.mean() if yy.size else np.nan
        if "ece" in metrics:
            d["ece"] = ece(yy, pp)
        if "oe" in metrics:
            d["oe"] = n1 / pp.sum() if pp.sum() > 0 else np.nan
        if "brier" in metrics:
            d["brier"] = np.mean((pp - yy) ** 2)
        if "mean_pred" in metrics:
            d["mean_pred"] = pp.mean()
        res[g] = d
    return res


def subgroup_performance(y, p, groups, thr: float, order: Sequence, ref=None, min_n: int = 30,
                         n_boot: int = 1000, seed: int = 42,
                         metrics: Sequence[str] = ("auroc", "sens", "spec", "ppv", "flag_rate", "ece", "oe", "brier"),
                         gap_groups: Optional[Sequence] = None) -> dict:
    """Group-wise metrics with stratified bootstrap intervals, signed differences
    versus a reference group, and max-minus-min gaps across ``gap_groups``."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    g = np.asarray(groups)
    order = [o for o in order if (g == o).sum() >= min_n]
    gap_groups = [o for o in (gap_groups or order) if o in order]
    idx = {o: np.where(g == o)[0] for o in order}
    pt = _group_stats(y, p, thr, idx, metrics)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        bidx = {o: rng.choice(ix, ix.size, replace=True) for o, ix in idx.items()}
        boots.append(_group_stats(y, p, thr, bidx, metrics))
    rows = []
    for o in order:
        for m in metrics:
            v = [b[o][m] for b in boots]
            lo, hi = (np.nanpercentile(v, [2.5, 97.5]) if n_boot else (np.nan, np.nan))
            row = dict(group=o, metric=m, estimate=pt[o][m], lo=lo, hi=hi, n=int(idx[o].size),
                       events=int(y[idx[o]].sum()))
            if ref is not None and o != ref and ref in order:
                dv = [b[o][m] - b[ref][m] for b in boots]
                row.update(diff_vs_ref=pt[o][m] - pt[ref][m],
                           diff_lo=np.nanpercentile(dv, 2.5) if n_boot else np.nan,
                           diff_hi=np.nanpercentile(dv, 97.5) if n_boot else np.nan)
            rows.append(row)
    gaps = []
    for m in metrics:
        vals = [pt[o][m] for o in gap_groups]
        gp = np.nanmax(vals) - np.nanmin(vals) if len(vals) > 1 else np.nan
        bv = [np.nanmax([b[o][m] for o in gap_groups]) - np.nanmin([b[o][m] for o in gap_groups]) for b in boots]
        lo, hi = (np.nanpercentile(bv, [2.5, 97.5]) if n_boot else (np.nan, np.nan))
        gaps.append(dict(metric=m, gap=gp, lo=lo, hi=hi, groups="/".join(map(str, gap_groups))))
    return dict(table=pd.DataFrame(rows), gaps=pd.DataFrame(gaps))


def compare_paired(y, p_base, p_alt, thr_base: float, thr_alt: float, groups, order: Sequence,
                   ref=None, n_boot: int = 1000, seed: int = 42, min_n: int = 30,
                   gap_groups: Optional[Sequence] = None) -> pd.DataFrame:
    """Paired comparison of two models on the same patients (Step 4).

    For each group: change in AUROC, sensitivity, specificity, flag rate, ECE
    and O:E, and alert-decision flips per 1,000 patients (any direction, newly
    flagged and newly unflagged), with stratified bootstrap intervals. Rows with
    group == "GAP" report change in max-minus-min gaps across ``gap_groups``.
    """
    y = np.asarray(y).astype(int)
    pb = np.asarray(p_base, dtype=float)
    pa = np.asarray(p_alt, dtype=float)
    g = np.asarray(groups)
    order = [o for o in order if (g == o).sum() >= min_n]
    gap_groups = [o for o in (gap_groups or order) if o in order]
    idx = {o: np.where(g == o)[0] for o in order}
    mets = ("auroc", "sens", "spec", "flag_rate", "ece", "oe")

    def stat(ix_map):
        sb = _group_stats(y, pb, thr_base, ix_map, mets)
        sa = _group_stats(y, pa, thr_alt, ix_map, mets)
        res = {}
        for o, ix in ix_map.items():
            fb = pb[ix] >= thr_base
            fa = pa[ix] >= thr_alt
            r = {f"d_{m}": sa[o][m] - sb[o][m] for m in mets}
            r["flips_per_1000"] = 1000 * np.mean(fb != fa) if ix.size else np.nan
            r["newly_flagged_per_1000"] = 1000 * np.mean(~fb & fa) if ix.size else np.nan
            r["newly_unflagged_per_1000"] = 1000 * np.mean(fb & ~fa) if ix.size else np.nan
            dead = y[ix] == 1
            r["deaths_gained_per_100_deaths"] = 100 * np.mean(~fb[dead] & fa[dead]) if dead.any() else np.nan
            r["deaths_lost_per_100_deaths"] = 100 * np.mean(fb[dead] & ~fa[dead]) if dead.any() else np.nan
            res[o] = r
        gres = {}
        for m in ("auroc", "sens", "ece", "flag_rate"):
            vb = [sb[o][m] for o in gap_groups]
            va = [sa[o][m] for o in gap_groups]
            gres[f"d_gap_{m}"] = (np.nanmax(va) - np.nanmin(va)) - (np.nanmax(vb) - np.nanmin(vb))
        res["GAP"] = gres
        if ref is not None and ref in ix_map:
            for o in ix_map:
                if o == ref:
                    continue
                for m in ("auroc", "sens", "flag_rate"):
                    res[o][f"dd_{m}_vs_ref"] = res[o][f"d_{m}"] - res[ref][f"d_{m}"]
                res[o]["dd_flips_per_1000_vs_ref"] = res[o]["flips_per_1000"] - res[ref]["flips_per_1000"]
        return res

    pt = stat(idx)
    rng = np.random.default_rng(seed)
    boots = [stat({o: rng.choice(ix, ix.size, replace=True) for o, ix in idx.items()}) for _ in range(n_boot)]
    rows = []
    for o in list(order) + ["GAP"]:
        for k, v in pt[o].items():
            bv = [b[o].get(k, np.nan) for b in boots]
            lo, hi = (np.nanpercentile(bv, [2.5, 97.5]) if n_boot else (np.nan, np.nan))
            rows.append(dict(group=o, quantity=k, estimate=v, lo=lo, hi=hi,
                             n=int(idx[o].size) if o in idx else np.nan))
    return pd.DataFrame(rows)


def classify_margin(est, lo, hi, margin: float) -> str:
    """Classify an effect against a practical margin (two-sided equivalence logic).

    Negligible   : interval entirely inside (-margin, +margin)
    Important    : interval entirely beyond +margin or -margin
    Inconclusive : otherwise
    """
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (est, lo, hi)):
        return "Not estimable"
    if lo > -margin and hi < margin:
        return "Negligible"
    if lo >= margin or hi <= -margin:
        return "Important"
    return "Inconclusive"


# ---------------------------------------------------------------------------
# Step 4L: query-only probe of a fitted model
# ---------------------------------------------------------------------------
def missingness_probe(predict_fn: Callable, X: pd.DataFrame, concept_cols: Dict[str, List[str]],
                      groups, thr: float, order: Sequence, mode: str = "mask",
                      fill_values: Optional[Dict[str, float]] = None, max_rows: Optional[int] = None,
                      seed: int = 0, n_boot: int = 0) -> pd.DataFrame:
    """Deployer-side probe that needs only the ability to score inputs.

    mode = "mask": for patients in whom a measurement concept was recorded, hide
                   it (all of its derived inputs set to missing) and record the
                   change in predicted risk and in alert status.
    mode = "fill": for patients in whom a concept was not recorded, supply a
                   reference value (``fill_values``) and record the change.
    """
    rng = np.random.default_rng(seed)
    X = X.reset_index(drop=True)
    g = np.asarray(groups)
    if max_rows is not None and len(X) > max_rows:
        keep = np.sort(rng.choice(len(X), max_rows, replace=False))
        X = X.iloc[keep].reset_index(drop=True)
        g = g[keep]
    base = np.asarray(predict_fn(X), dtype=float)
    rows = []
    for concept, cols in concept_cols.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        observed = X[cols].notna().any(axis=1).values
        sel = observed if mode == "mask" else ~observed
        if sel.sum() == 0:
            continue
        Xc = X.loc[sel].copy()
        if mode == "mask":
            Xc[cols] = np.nan
        else:
            for c in cols:
                Xc[c] = (fill_values or {}).get(c, np.nan)
        pc = np.asarray(predict_fn(Xc), dtype=float)
        b = base[sel]
        d = pc - b
        flip = (pc >= thr) != (b >= thr)
        gs = g[sel]
        for o in list(order) + ["All"]:
            m = np.ones(gs.size, bool) if o == "All" else gs == o
            if m.sum() == 0:
                continue
            row = dict(concept=concept, mode=mode, group=o, n=int(m.sum()),
                             share_of_group=float(m.sum() / max((g == o).sum(), 1)) if o != "All" else float(sel.mean()),
                             mean_delta_pp=100 * float(d[m].mean()),
                             mean_abs_delta_pp=100 * float(np.abs(d[m]).mean()),
                             flips_per_1000=1000 * float(flip[m].mean()),
                             newly_flagged_per_1000=1000 * float(((pc >= thr) & (b < thr))[m].mean()),
                             newly_unflagged_per_1000=1000 * float(((pc < thr) & (b >= thr))[m].mean()))
            if n_boot and m.sum() > 1:
                dm_, fm_ = d[m], flip[m].astype(float)
                ii = rng.integers(0, dm_.size, size=(n_boot, dm_.size))
                bd, bf = 100 * dm_[ii].mean(axis=1), 1000 * fm_[ii].mean(axis=1)
                row.update(mean_delta_lo=float(np.percentile(bd, 2.5)), mean_delta_hi=float(np.percentile(bd, 97.5)),
                           flips_lo=float(np.percentile(bf, 2.5)), flips_hi=float(np.percentile(bf, 97.5)))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Recalibration
# ---------------------------------------------------------------------------
def platt_fit(p, y):
    """Logistic recalibration: logit(y) = a + b * logit(p). Returns (a, b)."""
    lp = logit(p)
    beta, _, _ = _newton_logit(np.column_stack([np.ones_like(lp), lp]), np.asarray(y, float))
    return float(beta[0]), float(beta[1])


def platt_apply(p, ab):
    return expit(ab[0] + ab[1] * logit(p))


def group_platt_fit(p, y, groups, min_events: int = 20, min_n: int = 50):
    """Separate Platt fits per group; groups below the event/size floor use the global fit."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    g = np.asarray(groups)
    glob = platt_fit(p, y)
    fits = {"__global__": glob}
    for o in pd.unique(g):
        m = g == o
        ev = y[m].sum()
        if m.sum() >= min_n and min(ev, m.sum() - ev) >= min_events:
            fits[o] = platt_fit(p[m], y[m])
    return fits


def group_platt_apply(p, groups, fits):
    p = np.asarray(p, float)
    g = np.asarray(groups)
    out = platt_apply(p, fits["__global__"])
    for o, ab in fits.items():
        if o == "__global__":
            continue
        m = g == o
        out[m] = platt_apply(p[m], ab)
    return out


def partial_pool_fit(p, y, groups, tau: float = 0.3):
    """Global Platt plus group offsets shrunk towards zero (normal prior, SD = tau on log-odds)."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    g = np.asarray(groups)
    a, b = platt_fit(p, y)
    off = a + b * logit(p)
    lam = 1.0 / (2 * tau * tau)
    fits = {"__global__": (a, b)}
    for o in pd.unique(g):
        m = g == o
        d = 0.0
        for _ in range(50):
            mu = expit(off[m] + d)
            grad = np.sum(y[m] - mu) - 2 * lam * d
            hess = np.sum(mu * (1 - mu)) + 2 * lam
            step = grad / hess
            d += step
            if abs(step) < 1e-9:
                break
        fits[o] = (a + d, b)
    return fits


def isotonic_fit(p, y):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
    iso.fit(np.asarray(p, float), np.asarray(y, float))
    return iso


def temperature_fit(p, y, groups=None, lam: float = 0.0, bounds=(0.05, 20.0)):
    """Single temperature T on the log-odds. lam > 0 adds lam * worst-group ECE to overall ECE
    (fairness-aware variant); lam = 0 minimises negative log-likelihood."""
    from scipy.optimize import minimize_scalar
    lp = logit(p)
    y = np.asarray(y, float)
    g = None if groups is None else np.asarray(groups)

    def obj(T):
        q = expit(lp / T)
        if lam == 0:
            q = clip_p(q)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        worst = 0.0
        if g is not None:
            for o in pd.unique(g):
                m = g == o
                if m.sum() >= 30:
                    worst = max(worst, ece(y[m], q[m]))
        return ece(y, q) + lam * worst
    res = minimize_scalar(obj, bounds=bounds, method="bounded")
    return float(res.x)


# ---------------------------------------------------------------------------
# Meta-analysis across sites
# ---------------------------------------------------------------------------
def dl_meta(est, se) -> dict:
    """DerSimonian-Laird random-effects pooling of site-level estimates."""
    est = np.asarray(est, float)
    se = np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    k = est.size
    if k < 2:
        return dict(k=k, pooled=np.nan, lo=np.nan, hi=np.nan, tau2=np.nan, i2=np.nan, q=np.nan, q_p=np.nan)
    w = 1 / se ** 2
    fe = np.sum(w * est) / np.sum(w)
    q = np.sum(w * (est - fe) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1 / (se ** 2 + tau2)
    pooled = np.sum(wr * est) / np.sum(wr)
    sep = math.sqrt(1 / np.sum(wr))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    pi_half = 1.96 * math.sqrt(tau2 + sep ** 2)
    return dict(k=k, pooled=pooled, lo=pooled - 1.96 * sep, hi=pooled + 1.96 * sep, tau2=tau2,
                i2=i2, q=q, q_p=float(stats.chi2.sf(q, k - 1)), pi_lo=pooled - pi_half, pi_hi=pooled + pi_half)


# ---------------------------------------------------------------------------
# Preprocessing for models that are, or are not, allowed to see absence
# ---------------------------------------------------------------------------
class MDLAPreprocessor:
    """Training-median imputation with optional concept-level missingness indicators.

    access = "impute"     : values imputed; absence is hidden from the model
    access = "indicators" : values imputed plus one indicator per measurement concept
    access = "native"     : values passed with NaN (for learners that route missing values)
    """

    def __init__(self, feature_cols: Sequence[str], concept_cols: Dict[str, List[str]],
                 access: str = "impute", scale: bool = False):
        assert access in ("impute", "indicators", "native")
        self.feature_cols = list(feature_cols)
        self.concept_cols = {k: [c for c in v if c in self.feature_cols] for k, v in concept_cols.items()}
        self.concept_cols = {k: v for k, v in self.concept_cols.items() if v}
        self.access = access
        self.scale = scale

    def fit(self, X: pd.DataFrame):
        Xf = X[self.feature_cols].astype(float)
        self.medians_ = Xf.median()
        self.medians_ = self.medians_.fillna(0.0)
        Z = self._values(X)
        if self.scale:
            self.mu_ = np.nanmean(Z, axis=0)
            sd = np.nanstd(Z, axis=0)
            self.sd_ = np.where(sd > 0, sd, 1.0)
        return self

    def _values(self, X):
        Xf = X[self.feature_cols].astype(float)
        if self.access == "native":
            return Xf.values
        Xi = Xf.fillna(self.medians_)
        Z = Xi.values
        if self.access == "indicators":
            ind = np.column_stack([X[cols].isna().all(axis=1).astype(float).values
                                   for cols in self.concept_cols.values()])
            Z = np.column_stack([Z, ind])
        return Z

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._values(X)
        if self.scale:
            Z = (Z - self.mu_) / self.sd_
            if self.access == "native":
                pass
        return Z.astype(np.float32)

    @property
    def feature_names_out(self) -> List[str]:
        names = list(self.feature_cols)
        if self.access == "indicators":
            names += [f"absent__{k}" for k in self.concept_cols]
        return names


# ---------------------------------------------------------------------------
# Governance synthesis
# ---------------------------------------------------------------------------
def decision_from_checks(checks: pd.DataFrame, screen_rule: str = "detectable") -> dict:
    """Combine check verdicts into one pre-specified deployment recommendation.

    ``checks`` needs columns: check, role ("screen", "harm", "calibration",
    "mapping"; rows with any other role, for example "behaviour", are
    reported but do not enter the rule), verdict ("Negligible",
    "Inconclusive", "Important", "Not estimable") and detectable (bool).

    RED   : any harm or mapping check is Important.
    AMBER : the screen is positive and no harm check is Important; or any
            harm check is Inconclusive; or a calibration check is Important
            (local recalibration needed).
    GREEN : otherwise.

    ``screen_rule`` defines a positive screen:
      "detectable" (default): any screen interval excludes zero, or any screen
                    check is Important. Precautionary; in large samples small
                    differences are usually detectable.
      "margin"    : any screen check is Important or Inconclusive against its
                    practical margin (statistical detectability alone does not
                    count).
    """
    if screen_rule not in ("detectable", "margin"):
        raise ValueError("screen_rule must be 'detectable' or 'margin'")
    c = checks.copy()
    c = c[c["role"].isin(["screen", "harm", "calibration", "mapping"])]
    harm = c[c["role"].isin(["harm", "mapping"])]
    screen = c[c["role"] == "screen"]
    cal = c[c["role"] == "calibration"]
    reasons = []
    if (harm["verdict"] == "Important").any():
        reasons += [f"Important: {r}" for r in harm.loc[harm["verdict"] == "Important", "check"]]
        return dict(decision="RED", reasons=reasons)
    if screen_rule == "detectable":
        pos = screen["detectable"].fillna(False).astype(bool) | (screen["verdict"] == "Important")
    else:
        pos = screen["verdict"].isin(["Important", "Inconclusive"])
    screen_pos = bool(pos.any())
    if screen_pos:
        reasons.append("Screen positive: " + "; ".join(screen.loc[pos, "check"]))
    inc = harm[harm["verdict"] == "Inconclusive"]
    if len(inc):
        reasons += [f"Inconclusive: {r}" for r in inc["check"]]
    if (cal["verdict"] == "Important").any():
        reasons += [f"Calibration action needed: {r}" for r in cal.loc[cal["verdict"] == "Important", "check"]]
    if screen_pos or len(inc) or (cal["verdict"] == "Important").any():
        return dict(decision="AMBER", reasons=reasons)
    return dict(decision="GREEN", reasons=["No check positive or inconclusive"])
