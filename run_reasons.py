"""Turn a score into reasons a member, a lender and a lawyer can each read.

Run:  python run_reasons.py
Writes reports/reasons.json and reports/sample_notice.md.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from scorelab import models as md, reasons as rs
from scorelab.data import load

warnings.filterwarnings("ignore")
P = load()
X, y, tr, va, te = P.X, P.y, P.train, P.valid, P.test
cols = md.FEATURES
models = {"unconstrained": md.fit_gbm(X, y, tr, va), "monotone": md.fit_gbm(X, y, tr, va, monotone=True)}
res = {}

for name, m in models.items():
    C = rs.contributions(m, X[te], cols)
    raw = m.booster_.predict(X.loc[te, cols], raw_score=True)
    assert np.allclose(C.sum(axis=1), raw, atol=1e-6), "contributions must add up to the model output"
    # a reason must not contradict the facts: "low income" given to someone with high income is indefensible
    checks = {}
    for inp, direction in [("est_monthly_income", -1), ("avg_balance_14d", -1), ("cushion_after_loan", -1),
                           ("days_negative_30d", 1), ("advance_apps_60d", 1)]:
        x = X.loc[te, inp].to_numpy()
        favourable = x >= np.nanquantile(x, 0.75) if direction == -1 else x <= np.nanquantile(x, 0.25)
        top4 = np.argsort(-C[cols].to_numpy(), axis=1)[:, :4]
        is_reason = (top4 == cols.index(inp)).any(axis=1) & (C[inp].to_numpy() > 0.02)
        checks[inp] = float((is_reason & favourable).sum() / max(favourable.sum(), 1))
    res[name] = {"contradictory_reason_rate": checks, "reason_frequency": rs.reason_frequency(C).round(3).to_dict()}

m = models["monotone"]
C = rs.contributions(m, X[te], cols)
p = m.predict_proba(X.loc[te, cols])[:, 1]
order = np.argsort(-p)
idx = X[te].index[order[[5, 60, 200]]]
# how often would the un-fixed wording have told a member something false?
fam = rs.by_family(C)
no_payday = X.loc[te, "due_days_after_payday"].isna().to_numpy()
top4 = np.argsort(-fam.to_numpy(), axis=1)[:, :4]
pay_is_reason = (np.array(fam.columns)[top4] == "pay_timing").any(axis=1) & (fam["pay_timing"].to_numpy() > 0)
res["pay_timing_reason_with_no_payday_found"] = {"applicants": int((pay_is_reason & no_payday).sum()),
                                                 "share_of_test": float((pay_is_reason & no_payday).mean())}
examples = []
for i in idx:
    r = rs.top_reasons(C.loc[i], X.loc[i])
    examples.append({"request_id": P.requests.loc[i, "request_id"], "score": int(md.to_score(p[list(X[te].index).index(i)])),
                     "amount": float(P.requests.loc[i, "amount"]), "reasons": r})
res["examples"] = examples
Path("reports/reasons.json").write_text(json.dumps(res, indent=2, default=float))

e = examples[0]
notice = ["# Sample notice (simulated applicant)", "",
          f"Your request for ${e['amount']:.0f} was given a score of {e['score']} out of 99.", "",
          "The main reasons for this score were:", ""]
notice += [f"{k + 1}. {r['member_reason']}." for k, r in enumerate(e["reasons"])]
notice += ["", "These reasons come from the bank account activity you shared with us in the 90 days before your request.",
           "", "## The same decision, three readers", "", "| Reader | What they see |", "|---|---|",
           "| Member | " + "; ".join(r["member_reason"] for r in e["reasons"]) + " |",
           "| Lender | " + ", ".join(r["lender_note"] for r in e["reasons"]) + " |",
           "| Legal and compliance | " + "; ".join(f"{r['family']}: {r['lead_input']} = {r['lead_value']}, contribution {r['contribution']:+.2f} log-odds" for r in e["reasons"]) + " |"]
Path("reports/sample_notice.md").write_text("\n".join(notice) + "\n", encoding="utf-8")
print(json.dumps(res, indent=1, default=float)[:3500])
