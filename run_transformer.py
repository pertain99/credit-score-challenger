"""Train the transaction transformer two ways and save its predictions.

Run:  python run_transformer.py        (about 10 minutes on a laptop CPU)
Writes data/p_transformer.npz and reports/transformer.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from cashflow import metrics as M
from scorelab import sequence as sq
from scorelab.data import TRAIN_END, load

torch.set_num_threads(4)
P = load()
seq = sq.build_sequences(P.requests, P.transactions, P.accounts)
y = np.nan_to_num(P.y)
tr, va, te = (np.flatnonzero(m) for m in (P.train, P.valid, P.test))
everyone = np.arange(len(y))
print(f"sequences built: mean length {(seq['cat'] > 0).sum(1).mean():.1f} tokens", flush=True)
log = lambda s: print(s, flush=True)
out, res = {}, {}

torch.manual_seed(0)
t0 = time.time()
m, best = sq.finetune(sq.TxnTransformer(), seq, y, tr, va, log=log)
out["scratch"] = sq.predict(m, seq, everyone)
res["supervised only"] = {"valid_auc": best, "test_auc": M.auc(P.y[te], out["scratch"][te]), "seconds": time.time() - t0}
print(res["supervised only"], flush=True)

# pretraining may use every request made before the training cut-off, funded or not: no labels are involved
torch.manual_seed(0)
t0 = time.time()
pre_idx = np.flatnonzero((P.requests["requested_at"] < TRAIN_END).to_numpy())
m2 = sq.pretrain(sq.TxnTransformer(), seq, pre_idx, epochs=5, log=log)
m2, best = sq.finetune(m2, seq, y, tr, va, log=log)
out["pretrained"] = sq.predict(m2, seq, everyone)
res["pretrained on all requests, then supervised"] = {
    "valid_auc": best, "test_auc": M.auc(P.y[te], out["pretrained"][te]), "seconds": time.time() - t0,
    "pretraining_requests": int(len(pre_idx)), "labelled_training_loans": int(len(tr))}
print(res["pretrained on all requests, then supervised"], flush=True)

res["parameters"] = int(sum(p.numel() for p in m2.parameters()))
Path("reports").mkdir(exist_ok=True)
np.savez_compressed("data/p_transformer.npz", **out)
torch.save(m2.state_dict(), "data/transformer.pt")
Path("reports/transformer.json").write_text(json.dumps(res, indent=2))
