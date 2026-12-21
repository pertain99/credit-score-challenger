import numpy as np
import pandas as pd
import pytest
import torch

from cashflow import metrics as M
from scorelab import models as md, reasons as rs, sequence as sq
from scorelab.data import load


@pytest.fixture(scope="session")
def P(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    return load(raw=str(root / "raw"), n_requests=6000, seed=5)


@pytest.fixture(scope="session")
def mono(P):
    return md.fit_gbm(P.X, P.y, P.train, P.valid, monotone=True)


def test_splits_are_ordered_in_time_and_disjoint(P):
    d = P.requests["requested_at"]
    assert d[P.train].max() < d[P.valid].min() <= d[P.valid].max() < d[P.test].min()
    assert not (P.train & P.test).any() and np.isfinite(P.y[P.train]).all()


def test_monotone_model_respects_its_constraints(P, mono):
    row = P.X.loc[P.test, md.FEATURES].median().to_frame().T
    for col, sign in [("est_monthly_income", -1), ("days_negative_30d", 1), ("cushion_after_loan", -1)]:
        grid = np.nanquantile(P.X[col], np.linspace(0.02, 0.98, 25))
        probe = pd.concat([row] * len(grid), ignore_index=True)
        probe[col] = grid
        step = np.diff(mono.predict_proba(probe)[:, 1])
        assert (sign * step >= -1e-9).all(), f"{col} must move risk in one direction only"


def test_contributions_add_up_to_the_model_output(P, mono):
    X = P.X[P.test].head(200)
    C = rs.contributions(mono, X, md.FEATURES)
    assert np.allclose(C.sum(axis=1), mono.booster_.predict(X[md.FEATURES], raw_score=True), atol=1e-6)


def test_missing_payday_gets_its_own_wording(P, mono):
    X = P.X[P.test]
    C = rs.contributions(mono, X, md.FEATURES)
    no_payday = X.index[X["due_days_after_payday"].isna()]
    for i in no_payday[:200]:
        for r in rs.top_reasons(C.loc[i], X.loc[i]):
            assert "falls well after your payday" not in r["member_reason"]


def test_every_input_belongs_to_a_reason_family():
    assert set(md.FEATURES) <= set(rs.FAMILY_OF), set(md.FEATURES) - set(rs.FAMILY_OF)


def test_scorecard_is_better_than_chance_and_points_are_readable(P):
    cols = ["cushion_after_loan", "est_monthly_income", "days_negative_30d", "amount_to_income"]
    sc = md.Scorecard(cols).fit(P.X[P.train], P.y[P.train])
    assert M.auc(P.y[P.test], sc.predict_proba(P.X[P.test])) > 0.6
    assert set(sc.points_table()["input"]) == set(cols)


def test_transformer_ignores_padding(P):
    seq = sq.build_sequences(P.requests.head(8), P.transactions, P.accounts.head(8))
    torch.manual_seed(0)
    m = sq.TxnTransformer().eval()
    a = m(*sq._tensors(seq, np.arange(8)))
    seq["amt"][seq["cat"] == 0] = 9.0            # scribble on padded positions
    seq["day"][seq["cat"] == 0] = 5
    assert torch.allclose(a, m(*sq._tensors(seq, np.arange(8))), atol=1e-5)
