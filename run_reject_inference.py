"""Reject inference, checked against a truth that only a simulator can provide.

Run:  python run_reject_inference.py
Writes reports/reject_inference.json and docs/img/reject_inference.png.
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
from scorelab import models as md, reject as rj  # noqa: E402
from scorelab.data import TEST_END, TRAIN_END, VALID_END, load  # noqa: E402

warnings.filterwarnings("ignore")
P = load()
X, y, req = P.X, P.y, P.requests
funded = req["funded"].to_numpy()
truth = P.oracle["would_be_bad"].to_numpy().astype(float)       # exists only because the data is simulated
d = req["requested_at"]
in_train = (d < TRAIN_END).to_numpy()
in_test = ((d >= VALID_END) & (d < TEST_END)).to_numpy()
unf_train = in_train & ~funded
test_funded, test_unfunded = in_test & funded & P.labelled, in_test & ~funded

fits = {}
fits["funded loans only"] = md.fit_gbm(X, y, P.train, P.valid)
prop = rj.funding_propensity(X, funded.astype(int), in_train)
fits["reweighted by 1 / P(funded)"] = rj.reweighted(X, y, P.train, P.valid, prop)
p0 = fits["funded loans only"].predict_proba(X[md.FEATURES])[:, 1]
fits["fuzzy augmentation"] = rj.fuzzy_augmented(X, y, P.train, P.valid, unf_train, p0, uplift=1.0)
fits["fuzzy augmentation, odds x2 for declined"] = rj.fuzzy_augmented(X, y, P.train, P.valid, unf_train, p0, uplift=2.0)
fits["5% of declines funded at random"], explored = rj.with_exploration(X, y, truth, P.train, P.valid, unf_train, 0.05)
y_all = np.where(in_train, truth, y)
fits["oracle: every outcome known"] = md.fit_gbm(X, y_all, in_train, P.valid)

rows = []
for name, m in fits.items():
    p = m.predict_proba(X[md.FEATURES])[:, 1]
    top = in_test & (p <= np.quantile(p[in_test], 0.6))
    rows.append({
        "method": name,
        "auc_funded": M.auc(y[test_funded], p[test_funded]),
        "auc_all_applicants": M.auc(truth[in_test], p[in_test]),
        "auc_unfunded": M.auc(truth[test_unfunded], p[test_unfunded]),
        "predicted_bad_unfunded": float(p[test_unfunded].mean()),
        "true_bad_unfunded": float(truth[test_unfunded].mean()),
        "true_bad_rate_if_top_60pct_of_all_funded": float(truth[top].mean()),
    })
T = pd.DataFrame(rows)
res = {"methods": T.round(4).to_dict("records"),
       "unfunded_share_train": float(unf_train.sum() / in_train.sum()),
       "explored_loans": int(len(explored)),
       "explored_bad_rate": float(truth[explored].mean()),
       "funded_bad_rate_train": float(y[P.train].mean()),
       "propensity_auc": M.auc(funded[in_test].astype(int), prop[in_test]),
       # the same legacy-score band has a different bad rate for funded and unfunded: lenders saw something we did not
       "bad_rate_by_legacy_band": pd.DataFrame({"band": pd.cut(req["score_at_request"], [0, 60, 70, 80, 90, 100]).astype(str),
                                                "funded": funded, "bad": truth})[in_test]
           .groupby(["band", "funded"])["bad"].mean().unstack().round(3).reset_index().to_dict("records")}
Path("reports").mkdir(exist_ok=True)
Path("reports/reject_inference.json").write_text(json.dumps(res, indent=2, default=float))

fig, ax = plt.subplots(figsize=(7.6, 3.6))
Tp = T.iloc[::-1]
ax.barh(Tp["method"], Tp["predicted_bad_unfunded"], color="#2b6cb0")
ax.axvline(T["true_bad_unfunded"][0], color="#c05621", lw=2)
ax.text(T["true_bad_unfunded"][0] + 0.003, -0.45, "true bad rate", color="#c05621", va="bottom")
ax.set_xlabel("Predicted bad rate for never-funded requests, June to September")
ax.set_title("Only real outcomes fix the optimism about declined applicants", loc="left", fontweight="bold")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig("docs/img/reject_inference.png", dpi=130, bbox_inches="tight")
pd.set_option("display.width", 220)
print(T.round(4).to_string(index=False))
print({k: v for k, v in res.items() if k != "methods"})
