"""Fair-lending measurement.

The protected-class label is never a model input. It is used here only to measure what
a model does to each group, and to search for a model that performs as well with less
disparity (a "less discriminatory alternative").
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from cashflow import metrics as M

from .models import FEATURES, fit_gbm


def air_curve(p, group, shares=np.arange(0.3, 0.91, 0.05)) -> pd.DataFrame:
    """Adverse impact ratio at each approval rate."""
    rows = []
    for s in shares:
        approved = p <= np.quantile(p, s)
        rows.append({"approval_rate": round(float(s), 2), "air": M.adverse_impact_ratio(approved, group),
                     "approved_A": approved[group == "A"].mean(), "approved_B": approved[group == "B"].mean()})
    return pd.DataFrame(rows)


def proxy_strength(X, group, fit_mask, test_mask, cols=FEATURES) -> pd.DataFrame:
    """How well does each input, alone, predict group membership? AUC 0.5 = no information."""
    g = (group == "B").astype(int)
    rows = []
    for c in cols:
        x = X[[c]]
        m = lgb.LGBMClassifier(n_estimators=60, num_leaves=7, min_child_samples=100, verbose=-1, random_state=0)
        m.fit(x[fit_mask], g[fit_mask])
        rows.append({"input": c, "auc_predicting_group": M.auc(g[test_mask], m.predict_proba(x[test_mask])[:, 1]),
                     "smd": M.standardized_mean_difference(X[c], group)})
    return pd.DataFrame(rows).sort_values("auc_predicting_group", ascending=False)


def group_calibration(y, p, group) -> pd.DataFrame:
    """Does the same predicted risk mean the same observed risk in each group?"""
    df = pd.DataFrame({"y": y, "p": p, "group": group})
    df["band"] = pd.qcut(df["p"], 5, labels=["safest", "2", "3", "4", "riskiest"])
    return df.groupby(["band", "group"], observed=True).agg(loans=("y", "size"), predicted=("p", "mean"),
                                                            observed=("y", "mean")).reset_index()


def lda_search(X, y, group, train, valid, test, approval_rate: float = 0.6, cols=FEATURES, max_drop: int = 5,
               candidates=None):
    """Greedy search for a less discriminatory alternative.

    At each step drop the one input whose removal raises AIR the most per point of AUC lost.
    Returns the path, so that the trade-off between accuracy and disparity can be seen.
    """
    def evaluate(c):
        m = fit_gbm(X, y, train, valid, cols=c, monotone=True)
        p = m.predict_proba(X[c])[:, 1]
        return {"auc": M.auc(y[test], p[test]),
                "air": M.adverse_impact_ratio(p[test] <= np.quantile(p[test], approval_rate), group[test]),
                "bad_rate_approved": M.bad_rate_at_approval(y[test], p[test], approval_rate)}

    current = list(cols)
    path = [{"dropped": "(none)", "n_inputs": len(current), **evaluate(current)}]
    for _ in range(max_drop):
        base = path[-1]
        best = None
        for c in [k for k in current if candidates is None or k in candidates]:
            trial = [k for k in current if k != c]
            r = evaluate(trial)
            gain = (r["air"] - base["air"]) / max(base["auc"] - r["auc"], 0.002)
            if best is None or gain > best[0]:
                best = (gain, c, r)
        if best[2]["air"] <= base["air"]:
            break
        current.remove(best[1])
        path.append({"dropped": best[1], "n_inputs": len(current), **best[2]})
    return pd.DataFrame(path)
