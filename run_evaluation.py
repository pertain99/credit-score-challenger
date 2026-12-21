"""Champion versus challengers: rank ordering, calibration, stability, and where each one wins.

Run:  python run_evaluation.py      (after run_transformer.py, which is optional)
Writes reports/evaluation.json, data/preds.parquet and figures in docs/img/.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cashflow import metrics as M  # noqa: E402
from scorelab import models as md  # noqa: E402
from scorelab.data import load  # noqa: E402

warnings.filterwarnings("ignore")
IMG, REP = Path("docs/img"), Path("reports")
INK, BLUE, ORANGE, GREY, GREEN = "#1f2933", "#2b6cb0", "#c05621", "#9aa5b1", "#2f855a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "figure.dpi": 130, "savefig.bbox": "tight"})
APPROVE = 0.60
SCORECARD_INPUTS = ["cushion_after_loan", "est_monthly_income", "amount_to_income", "days_negative_30d",
                    "overdraft_fees_30d", "advance_apps_60d", "obligations_to_income", "weekly_income_cv",
                    "due_days_after_payday", "balance_trend", "avg_balance_90d", "history_days"]


def clip(p):
    return np.clip(p, 1e-5, 1 - 1e-5)


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    REP.mkdir(exist_ok=True)
    P = load()
    X, y, tr, va, te, st = P.X, P.y, P.train, P.valid, P.test, P.stress
    req = P.requests

    raw = {"legacy score": 1 - req["score_at_request"].to_numpy() / 100.0}
    sc = md.Scorecard(list(SCORECARD_INPUTS)).fit(X[tr], y[tr])
    raw["scorecard"] = sc.predict_proba(X)
    gbm = md.fit_gbm(X, y, tr, va)
    raw["gradient boosting"] = gbm.predict_proba(X[md.FEATURES])[:, 1]
    mono = md.fit_gbm(X, y, tr, va, monotone=True)
    raw["gradient boosting, monotone"] = mono.predict_proba(X[md.FEATURES])[:, 1]
    tf_file = Path("data/p_transformer.npz")
    if tf_file.exists():
        z = np.load(tf_file)
        raw["transformer, supervised only"] = z["scratch"]
        raw["transformer, pretrained"] = z["pretrained"]
        stack = np.column_stack([logit(clip(raw["gradient boosting, monotone"])), logit(clip(z["pretrained"]))])
        lr = LogisticRegression(C=10).fit(stack[va], y[va])
        raw["blend: boosting + transformer"] = lr.predict_proba(stack)[:, 1]
        blend_w = (lr.coef_[0] / lr.coef_[0].sum()).round(3).tolist()
    else:
        blend_w = None

    # calibrate every model on the validation period, so calibration is compared like for like
    cal = {k: md.calibrate(p[va], y[va])(p) for k, p in raw.items()}
    res = {"sizes": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum()), "stress": int(st.sum())},
           "bad_rate": {k: round(float(y[m].mean()), 4) for k, m in [("train", tr), ("valid", va), ("test", te), ("stress", st)]},
           "gbm_trees": {"unconstrained": int(gbm.best_iteration_), "monotone": int(mono.best_iteration_)},
           "blend_weights_boosting_transformer": blend_w}

    table = []
    for k, p in cal.items():
        lo, hi = M.bootstrap_ci(M.auc, y[te], raw[k][te], 400)
        table.append({
            "model": k, "auc": M.auc(y[te], raw[k][te]), "auc_low": lo, "auc_high": hi, "ks": M.ks(y[te], raw[k][te]),
            "brier": M.brier(y[te], p[te]), "ece": M.ece(y[te], p[te]),
            "bad_rate_at_60pct_approval": M.bad_rate_at_approval(y[te], raw[k][te], APPROVE),
            "air_at_60pct": M.adverse_impact_ratio(raw[k][te] <= np.quantile(raw[k][te], APPROVE), P.group[te]),
            "auc_stress": M.auc(y[st], raw[k][st]), "predicted_stress": float(p[st].mean()),
        })
    T = pd.DataFrame(table)
    res["observed_bad_rate_stress"] = float(y[st].mean())
    res["models"] = T.round(4).to_dict("records")

    champ, chall = "legacy score", "gradient boosting, monotone"
    res["challenger_vs_champion"] = M.paired_bootstrap_diff(M.auc, y[te], raw[chall][te], raw[champ][te], 500)
    res["monotone_cost"] = M.paired_bootstrap_diff(M.auc, y[te], raw[chall][te], raw["gradient boosting"][te], 500)
    if blend_w:
        res["transformer_vs_boosting"] = M.paired_bootstrap_diff(M.auc, y[te], raw["transformer, pretrained"][te], raw[chall][te], 500)
        res["blend_vs_boosting"] = M.paired_bootstrap_diff(M.auc, y[te], raw["blend: boosting + transformer"][te], raw[chall][te], 500)
        res["pretraining_gain"] = M.paired_bootstrap_diff(M.auc, y[te], raw["transformer, pretrained"][te],
                                                          raw["transformer, supervised only"][te], 500)

    # ---------------------------------------------------------------- stability by month
    month = req["requested_at"].dt.to_period("M").astype(str).to_numpy()
    by_month = []
    for mth in sorted(set(month[P.labelled & (req["requested_at"] >= "2026-04-01").to_numpy()])):
        mk = P.labelled & (month == mth)
        if mk.sum() < 300:
            continue
        row = {"month": mth, "loans": int(mk.sum()), "bad_rate": float(y[mk].mean())}
        for k in [champ, chall] + (["transformer, pretrained"] if blend_w else []):
            row[k] = M.auc(y[mk], raw[k][mk])
        row["predicted_" + chall] = float(cal[chall][mk].mean())
        row["score_psi_vs_train"] = M.psi(raw[chall][tr], raw[chall][mk])
        by_month.append(row)
    res["by_month"] = pd.DataFrame(by_month).round(4).to_dict("records")

    # ---------------------------------------------------------------- where the challenger wins and where it does not
    seg_def = {
        "all test loans": np.ones(len(y), bool),
        "bank history under 45 days": (X["history_days"] < 45).to_numpy(),
        "bank history 45 days or more": (X["history_days"] >= 45).to_numpy(),
        "mostly irregular income": (X["income_periodic_share"] < 0.5).to_numpy(),
        "mostly regular income": (X["income_periodic_share"] >= 0.5).to_numpy(),
        "amount under $150": (req["amount"] < 150).to_numpy(),
        "amount $300 or more": (req["amount"] >= 300).to_numpy(),
        "paid acquisition channel": (req["channel"] == "paid").to_numpy(),
        "legacy score 80 or higher": (req["score_at_request"] >= 80).to_numpy(),
        "legacy score under 70": (req["score_at_request"] < 70).to_numpy(),
    }
    segs = []
    for name, mk in seg_def.items():
        mk = mk & te
        d1 = M.paired_bootstrap_diff(M.auc, y[mk], raw[chall][mk], raw[champ][mk], 300)
        row = {"segment": name, "loans": int(mk.sum()), "bad_rate": float(y[mk].mean()),
               "auc_champion": M.auc(y[mk], raw[champ][mk]), "auc_challenger": M.auc(y[mk], raw[chall][mk]),
               "gain": d1["diff"], "gain_low": d1["low"], "gain_high": d1["high"]}
        if blend_w:
            d2 = M.paired_bootstrap_diff(M.auc, y[mk], raw["transformer, pretrained"][mk], raw[chall][mk], 300)
            row.update({"transformer_minus_boosting": d2["diff"], "tmb_low": d2["low"], "tmb_high": d2["high"]})
        segs.append(row)
    S = pd.DataFrame(segs)
    res["segments"] = S.round(4).to_dict("records")

    # ---------------------------------------------------------------- swap set and the new score's bands
    res["swap_set"] = M.swap_set(y[te], raw[champ][te], raw[chall][te], APPROVE).round(4).to_dict("records")
    new_score = md.to_score(cal[chall])
    bands = M.band_table(y[te], new_score[te], [0, 60, 70, 80, 85, 90, 95, 100], req.loc[te, "amount"])
    res["new_score_bands"] = bands.assign(band=bands["band"].astype(str)).round(4).to_dict("records")
    old_bands = M.band_table(y[te], req.loc[te, "score_at_request"], [0, 60, 70, 80, 85, 90, 95, 100], req.loc[te, "amount"])
    res["legacy_score_bands"] = old_bands.assign(band=old_bands["band"].astype(str)).round(4).to_dict("records")
    res["scorecard_inputs_kept"], res["scorecard_inputs_dropped_for_sign"] = sc.cols, sc.dropped_
    res["scorecard_iv"] = {k: round(float(v), 3) for k, v in sorted(sc.iv_.items(), key=lambda kv: -kv[1])}
    sc.points_table().round(2).to_csv(REP / "scorecard_points.csv", index=False)

    (REP / "evaluation.json").write_text(json.dumps(res, indent=2, default=float))
    out = pd.DataFrame({"request_id": req["request_id"]})
    for k in raw:
        out["raw|" + k], out["cal|" + k] = raw[k], cal[k]
    out.to_parquet("data/preds.parquet", index=False)

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    Tp = T.iloc[::-1]
    colors = [ORANGE if "legacy" in k else GREEN if "transformer" in k or "blend" in k else BLUE for k in Tp["model"]]
    ax.barh(Tp["model"], Tp["auc"], xerr=[Tp["auc"] - Tp["auc_low"], Tp["auc_high"] - Tp["auc"]], color=colors, capsize=3,
            error_kw={"ecolor": INK, "lw": 1})
    for i, v in enumerate(Tp["auc"]):
        ax.text(0.602, i, f"{v:.3f}", va="center", color="white", fontweight="bold")
    ax.set_xlim(0.6, 0.82)
    ax.set_xlabel("Out-of-time AUC, June to September loans (95% interval)")
    ax.set_title("Champion and challengers", loc="left", fontweight="bold")
    fig.savefig(IMG / "model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, mk, ttl in [(axes[0], te, "June to September (normal)"), (axes[1], st, "October onward (economy worsens)")]:
        ct = M.calibration_table(y[mk], cal[chall][mk], 8)
        ax.plot([0, 0.6], [0, 0.6], color=GREY, lw=1, ls="--")
        ax.plot(ct["predicted"], ct["observed"], marker="o", color=BLUE)
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("Predicted bad rate")
    axes[0].set_ylabel("Observed bad rate")
    fig.suptitle("Calibration holds in the test period and breaks after the shift", x=0.07, ha="left", fontweight="bold")
    fig.savefig(IMG / "calibration.png")

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    Sp = S.iloc[::-1]
    ax.errorbar(Sp["gain"], Sp["segment"], xerr=[Sp["gain"] - Sp["gain_low"], Sp["gain_high"] - Sp["gain"]], fmt="o",
                color=BLUE, ecolor=GREY, capsize=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("AUC of challenger minus AUC of legacy score (95% interval)")
    ax.set_title("Where the challenger wins", loc="left", fontweight="bold")
    fig.savefig(IMG / "segments.png")

    bm = pd.DataFrame(by_month)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(bm["month"], bm[champ], marker="o", color=ORANGE, label=champ)
    ax.plot(bm["month"], bm[chall], marker="o", color=BLUE, label=chall)
    if blend_w:
        ax.plot(bm["month"], bm["transformer, pretrained"], marker="o", color=GREEN, label="transformer, pretrained")
    ax.set_ylabel("AUC")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8)
    ax.set_title("Rank ordering by month of request", loc="left", fontweight="bold")
    fig.savefig(IMG / "auc_by_month.png")

    pd.set_option("display.width", 220)
    print(T.round(4).to_string(index=False))
    print(S.round(4).to_string(index=False))
    print(json.dumps({k: res[k] for k in res if k.endswith("boosting") or k in ("challenger_vs_champion", "monotone_cost", "pretraining_gain", "swap_set", "by_month")}, indent=1, default=float))


if __name__ == "__main__":
    main()
