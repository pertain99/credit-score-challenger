"""Reject inference: what to do about requests that were never funded.

Only funded loans have outcomes. A model trained on them is used to score everyone.
If lenders fund on information the model also has, the funded sample is still usable
(the missing outcomes are "missing at random" given the inputs). If lenders fund on
something the model cannot see, no reweighting can recover the truth: only outcomes
from loans that would normally be declined can.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .models import FEATURES, fit_gbm


def funding_propensity(X, funded, fit_mask, cols=FEATURES):
    """P(funded | inputs), fitted on all requests in the training period."""
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1,
                           random_state=0).fit(X.loc[fit_mask, cols], funded[fit_mask])
    return np.clip(m.predict_proba(X[cols])[:, 1], 0.02, 1.0)


def reweighted(X, y, train, valid, propensity):
    """Augmentation / inverse-propensity weighting: funded loans that look like declined ones count more."""
    return fit_gbm(X, y, train, valid, sample_weight=1.0 / propensity)


def fuzzy_augmented(X, y, train, valid, unfunded_train, p_unfunded, uplift: float = 1.0):
    """Fuzzy augmentation: add each unfunded request twice, as a bad with weight p and a good with weight 1-p.

    `uplift` multiplies the odds of bad for unfunded requests, a judgement that declined
    applicants are worse than funded ones who look the same.
    """
    odds = uplift * p_unfunded / (1 - p_unfunded)
    p = odds / (1 + odds)
    idx_f, idx_u = np.flatnonzero(train), np.flatnonzero(unfunded_train)
    rows = np.concatenate([idx_f, idx_u, idx_u])
    yy = np.concatenate([y[idx_f], np.ones(len(idx_u)), np.zeros(len(idx_u))])
    ww = np.concatenate([np.ones(len(idx_f)), p[idx_u], 1 - p[idx_u]])
    Xa = X.iloc[rows].reset_index(drop=True)
    tr = np.ones(len(rows), bool)
    Xv, yv = X.loc[valid, FEATURES], y[valid]
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)
    m.fit(Xa.loc[tr, FEATURES], yy, sample_weight=ww, eval_set=[(Xv, yv)], eval_metric="auc",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def with_exploration(X, y, y_truth, train, valid, unfunded_train, share: float = 0.05, seed: int = 0):
    """The experiment: fund a random `share` of would-be-declined requests and learn their outcomes.

    Explored loans are up-weighted by 1/share so they stand in for all unfunded requests.
    """
    rng = np.random.default_rng(seed)
    idx_u = np.flatnonzero(unfunded_train)
    explore = rng.choice(idx_u, int(share * len(idx_u)), replace=False)
    yy = y.copy()
    yy[explore] = y_truth[explore]
    tr = train.copy()
    tr[explore] = True
    w = np.ones(len(y))
    w[explore] = 1.0 / share
    return fit_gbm(X, yy, tr, valid, sample_weight=w), explore
