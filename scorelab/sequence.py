"""A transformer that reads the raw transaction sequence instead of hand-built features.

Each posted transaction before the request becomes one token (card purchases on the same
day are merged into a single token, which roughly halves the sequence length):

    token = embedding(category) + embedding(days before request) + linear(sign, log amount)

A [CLS] token carries four request-level numbers the sequence cannot know (loan amount, term,
balance at the bank-data pull, days of history). The encoder is two standard transformer
layers. Two training modes are supported:

* supervised only, on funded loans with a known outcome;
* masked-transaction pretraining on every request (funded or not, labelled or not),
  then supervised fine-tuning. Pretraining is how unlabelled, never-funded requests can
  contribute anything at all to a model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from cashflow.categorize import RULES
from cashflow.features import WINDOW, as_of_join

CATS = ["other"] + [c for c, _ in RULES]
CAT_ID = {c: i + 1 for i, c in enumerate(CATS)}          # 0 is padding
MASK_ID = len(CATS) + 1
MAX_LEN = 64


def build_sequences(requests: pd.DataFrame, transactions: pd.DataFrame, accounts: pd.DataFrame, max_len: int = MAX_LEN):
    """Return dict of arrays: cat [n, L], day [n, L], amt [n, L, 2], static [n, 4]. Most recent transactions kept."""
    j = as_of_join(requests, transactions, WINDOW)
    j = j[j["account_id"].str.endswith("-chk") & (j["cat"] != "own_transfer")]
    card = j["cat"] == "card"
    merged = j[card].groupby(["request_id", "days_before"], as_index=False)["amount"].sum().assign(cat="card")
    j = pd.concat([j.loc[~card, ["request_id", "days_before", "amount", "cat"]], merged], ignore_index=True)
    pos = pd.Series(np.arange(len(requests)), index=requests["request_id"].to_numpy())
    j = j.assign(row=pos.reindex(j["request_id"]).to_numpy()).sort_values(["row", "days_before"], kind="stable")
    j["k"] = j.groupby("row").cumcount()
    j = j[j["k"] < max_len]
    n = len(requests)
    cat = np.zeros((n, max_len), np.int64)
    day = np.zeros((n, max_len), np.int64)
    amt = np.zeros((n, max_len, 2), np.float32)
    r, k = j["row"].to_numpy(), j["k"].to_numpy()
    cat[r, k] = j["cat"].map(CAT_ID).to_numpy()
    day[r, k] = j["days_before"].to_numpy()
    a = j["amount"].to_numpy()
    amt[r, k, 0] = np.sign(a)
    amt[r, k, 1] = np.log1p(np.abs(a)) / 8.0
    acct = accounts.set_index("request_id").reindex(requests["request_id"])
    bal = acct["balance_at_pull"].to_numpy()
    static = np.stack([np.log(requests["amount"].to_numpy()) / 6, requests["term_days"].to_numpy() / 30,
                       np.sign(bal) * np.log1p(np.abs(bal)) / 8, acct["history_days"].to_numpy() / 90], axis=1)
    return {"cat": cat, "day": day, "amt": amt, "static": static.astype(np.float32)}


class TxnTransformer(nn.Module):
    def __init__(self, d: int = 48, heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.cat = nn.Embedding(MASK_ID + 1, d, padding_idx=0)
        self.day = nn.Embedding(WINDOW + 2, d)
        self.amt = nn.Linear(2, d)
        self.static = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.mlm_cat = nn.Linear(d, len(CATS) + 1)
        self.mlm_amt = nn.Linear(d, 1)

    def encode(self, cat, day, amt, static):
        x = self.cat(cat) + self.day(day) + self.amt(amt)
        cls = self.static(static).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)
        pad = torch.cat([torch.zeros(len(cat), 1, dtype=torch.bool), cat == 0], dim=1)
        return self.norm(self.encoder(x, src_key_padding_mask=pad)), pad

    def forward(self, cat, day, amt, static):
        h, pad = self.encode(cat, day, amt, static)
        keep = (~pad[:, 1:]).unsqueeze(-1).float()
        pooled = (h[:, 1:] * keep).sum(1) / keep.sum(1).clamp(min=1)       # mean over real transactions
        return self.head(torch.cat([h[:, 0], pooled], dim=1)).squeeze(-1)


def _batches(idx, size, rng=None):
    if rng is not None:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), size):
        yield idx[i:i + size]


def _tensors(seq, b):
    return (torch.from_numpy(seq["cat"][b]), torch.from_numpy(seq["day"][b]), torch.from_numpy(seq["amt"][b]),
            torch.from_numpy(seq["static"][b]))


def pretrain(model: TxnTransformer, seq, idx, epochs: int = 6, mask_rate: float = 0.15, lr: float = 1e-3, seed: int = 0,
             log=print):
    """Hide 15% of transactions; predict each hidden one's category and amount from the rest."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for b in _batches(idx, 256, rng):
            cat, day, amt, static = _tensors(seq, b)
            hide = (torch.rand(cat.shape) < mask_rate) & (cat > 0)
            if not hide.any():
                continue
            cat_in = cat.masked_fill(hide, MASK_ID)
            amt_in = amt.masked_fill(hide.unsqueeze(-1), 0.0)
            h, _ = model.encode(cat_in, day, amt_in, static)
            hh = h[:, 1:][hide]
            loss = (nn.functional.cross_entropy(model.mlm_cat(hh), cat[hide] - 1)
                    + nn.functional.mse_loss(model.mlm_amt(hh).squeeze(-1), (amt[..., 0] * amt[..., 1])[hide]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        log(f"  pretrain epoch {ep + 1}: loss {tot / nb:.3f}")
    return model


@torch.no_grad()
def predict(model: TxnTransformer, seq, idx) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(*_tensors(seq, b))).numpy() for b in _batches(idx, 1024)]
    return np.concatenate(out)


def finetune(model: TxnTransformer, seq, y, train_idx, valid_idx, epochs: int = 25, lr: float = 1e-3, patience: int = 4,
             seed: int = 0, log=print):
    """Supervised training with early stopping on validation AUC. Returns the best model state."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    best, best_state, bad_epochs = -1.0, None, 0
    yt = torch.from_numpy(y.astype(np.float32))
    for ep in range(epochs):
        model.train()
        for b in _batches(train_idx, 256, rng):
            loss = nn.functional.binary_cross_entropy_with_logits(model(*_tensors(seq, b)), yt[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        a = roc_auc_score(y[valid_idx], predict(model, seq, valid_idx))
        if a > best + 1e-4:
            best, best_state, bad_epochs = a, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
        log(f"  epoch {ep + 1}: validation AUC {a:.4f}")
        if bad_epochs >= patience:
            break
    model.load_state_dict(best_state)
    return model, best
