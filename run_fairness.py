"""Fair-lending checks: disparity at each approval rate, proxies, calibration by group, and a search for
a less discriminatory alternative.

Run:  python run_fairness.py
Writes reports/fairness.json and figures in docs/img/.
"""
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cashflow import metrics as M  # noqa: E402
from cashflow.features import BASELINE, PROXY  # noqa: E402
from scorelab import fairness as fl, models as md  # noqa: E402
from scorelab.data import load  # noqa: E402

warnings.filterwarnings("ignore")
P = load()
X, y, g, tr, va, te = P.X, P.y, P.group, P.train, P.valid, P.test
legacy = 1 - P.requests["score_at_request"].to_numpy() / 100
base = md.fit_gbm(X, y, tr, va, cols=BASELINE).predict_proba(X[BASELINE])[:, 1]
mono = md.fit_gbm(X, y, tr, va, monotone=True)
chall = mono.predict_proba(X[md.FEATURES])[:, 1]

res = {"group_share_B": float((g == "B").mean()),
       "bad_rate_by_group": {k: float(y[te & (g == k)].mean()) for k in "AB"}}
curves = {n: fl.air_curve(p[te], g[te]) for n, p in [("legacy score", legacy), ("3-input baseline", base), ("challenger", chall)]}
res["air_curve"] = {n: c.round(4).to_dict("records") for n, c in curves.items()}

# 1. which inputs carry information about group membership?
allreq = np.ones(len(y), bool)
d = P.requests["requested_at"]
fit_mask, test_mask = (d < "2026-04-01").to_numpy(), (d >= "2026-06-01").to_numpy()
prox = fl.proxy_strength(X, g, fit_mask, test_mask, cols=md.FEATURES + PROXY)
res["proxy_strength"] = prox.head(10).round(4).to_dict("records")

# 2. a tempting input that is only a proxy: share of card spend at one neighbourhood store
with_proxy = md.FEATURES + PROXY
p_proxy = md.fit_gbm(X, y, tr, va, cols=with_proxy).predict_proba(X[with_proxy])[:, 1]
p_plain = md.fit_gbm(X, y, tr, va).predict_proba(X[md.FEATURES])[:, 1]
air = lambda p: M.adverse_impact_ratio(p[te] <= np.quantile(p[te], 0.6), g[te])
res["proxy_input_test"] = {"auc_without": M.auc(y[te], p_plain[te]), "auc_with": M.auc(y[te], p_proxy[te]),
                           "auc_gain": M.paired_bootstrap_diff(M.auc, y[te], p_proxy[te], p_plain[te], 300),
                           "air_without": air(p_plain), "air_with": air(p_proxy)}

# 3. same predicted risk, same observed risk?
res["calibration_by_group"] = fl.group_calibration(y[te], chall[te], g[te]).round(4).to_dict("records")

# 4. less discriminatory alternative: drop inputs that cost disparity and buy little accuracy
cands = set(prox["input"].head(8)) & set(md.FEATURES)
path = fl.lda_search(X, y, g, tr, va, te, candidates=cands)
res["lda_path"] = path.round(4).to_dict("records")
Path("reports/fairness.json").write_text(json.dumps(res, indent=2, default=float))

fig, ax = plt.subplots(figsize=(7.0, 3.6))
for (n, c), col in zip(curves.items(), ["#c05621", "#9aa5b1", "#2b6cb0"]):
    ax.plot(c["approval_rate"], c["air"], marker="o", color=col, label=n)
ax.axhline(0.8, color="#1f2933", lw=0.8, ls="--")
ax.text(0.305, 0.805, "four-fifths rule of thumb", fontsize=8)
ax.set_xlabel("Share of requests approved")
ax.set_ylabel("Adverse impact ratio (B / A)")
ax.legend(frameon=False)
ax.set_title("A sharper model moved approvals away from group B", loc="left", fontweight="bold")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig("docs/img/air_curve.png", dpi=130, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(path["air"], path["auc"], marker="o", color="#2b6cb0")
for _, r in path.iterrows():
    ax.annotate(r["dropped"] if r["dropped"] != "(none)" else "all inputs", (r["air"], r["auc"]), fontsize=8,
                xytext=(5, 4), textcoords="offset points")
ax.set_xlabel("Adverse impact ratio at 60% approval (higher = less disparity)")
ax.set_ylabel("Out-of-time AUC")
ax.set_title("Searching for a less discriminatory alternative", loc="left", fontweight="bold")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig("docs/img/lda_frontier.png", dpi=130, bbox_inches="tight")
pd.set_option("display.width", 200)
print(prox.head(10).round(3).to_string(index=False)); print(path.round(4).to_string(index=False))
print(json.dumps(res["proxy_input_test"], indent=1, default=float)); print(pd.DataFrame(res["calibration_by_group"]).to_string(index=False))
print({n: c.set_index("approval_rate")["air"].round(3).to_dict() for n, c in curves.items()})
