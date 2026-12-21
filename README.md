# credit-score-challenger

Test newer credit models against the score in use today, and say plainly where they win and where they don't.

The setting is small-dollar, short-term lending scored on bank transactions. The champion is a legacy score built on three coarse inputs. The challengers are a points-based scorecard, gradient boosting with and without monotone constraints, and a transformer that reads the raw transaction sequence.

> All data is simulated by [`cashflow/simulate.py`](cashflow/simulate.py). No real customer, bank or lender data is used. The simulator also provides a ground truth that could never exist in real life (the outcome an unfunded request would have had), which is used only to check methods.

## Headline

Trained on 5,735 funded loans requested before April 2026, calibrated on April and May, tested on 4,453 loans requested June to September (13.2% bad).

![Champion and challengers](docs/img/model_comparison.png)

| Model | AUC (95% interval) | KS | Bad rate, safest 60% | Calibration error |
|---|---|---|---|---|
| Legacy score (champion) | 0.688 (0.666 to 0.713) | 0.28 | 7.9% | 0.018 |
| Scorecard, 11 inputs | 0.763 (0.740 to 0.783) | 0.43 | 5.9% | 0.020 |
| Gradient boosting | 0.761 (0.739 to 0.782) | 0.41 | 6.4% | 0.013 |
| **Gradient boosting, monotone** | **0.767 (0.745 to 0.788)** | 0.41 | **5.9%** | 0.014 |
| Transformer, supervised only | 0.736 (0.713 to 0.759) | 0.37 | 6.6% | 0.010 |
| Transformer, pretrained | 0.735 (0.713 to 0.759) | 0.35 | 6.7% | 0.013 |
| Blend of boosting and transformer | 0.767 (0.745 to 0.788) | 0.41 | 5.7% | 0.011 |

What I would tell an executive in two sentences: **the challenger separates good loans from bad clearly better than today's score, cutting the bad rate among the safest 60% of requests from 7.9% to 5.9%. The usual scores do not show that it is trained only on loans lenders chose to fund, that its probabilities ran 18% low once the simulated economy worsened, and that it shifts approvals away from one group.**

## Where the newer models win, and where they don't

**Monotone gradient boosting is the model to ship.** It beats the legacy score by 0.079 AUC (95% interval 0.058 to 0.104). Forcing 20 inputs to move risk in one direction only did not cost accuracy; it added 0.006 AUC (0.002 to 0.011), because the constraints stop the trees fitting noise.

**A scorecard a person can add up by hand is within noise of it.** Eleven binned inputs and a logistic regression reach 0.763. If the team needed a model that fits on one page, this is it. A twelfth input, estimated income, was dropped automatically because its coefficient came out the wrong way round once amount-to-income was in the model.

**The transformer does not win here.** It trails boosting by 0.032 AUC (0.017 to 0.046 worse). Adding it to a blend changes nothing (difference -0.0001, interval -0.002 to +0.001; the blend gives it 11% of the weight). Pretraining on 10,380 requests, including unfunded ones, did not help either (-0.001, interval -0.009 to +0.008).

Why: 5,735 labelled loans is small for a sequence model, and the hand-built inputs already encode what matters (the balance cushion, where the due date falls in the pay cycle). The transformer is closest to boosting exactly where hand-built inputs are weakest:

| Segment (test loans) | Loans | Transformer minus boosting, AUC | 95% interval |
|---|---|---|---|
| Mostly regular income | 3,105 | -0.040 | -0.062 to -0.016 |
| Mostly irregular income | 1,348 | -0.012 | -0.030 to +0.003 |
| Bank history under 45 days | 656 | -0.020 | -0.065 to +0.029 |
| Amount $300 or more | 641 | -0.007 | -0.044 to +0.032 |

That is where I would look next with more data: irregular earners and thin histories, with the sequence model as an extra input rather than a replacement.

**The challenger's gain is not proven everywhere.**

![Where the challenger wins](docs/img/segments.png)

For bank histories under 45 days the gain is +0.033 with an interval of -0.035 to +0.103. It may be no better than today's score for the newest members.

**Who moves.** At a 60% approval rate, 645 test loans swap in and 645 swap out. The loans swapped in went bad 7.4% of the time; the loans swapped out went bad 15.8% of the time.

## What the usual scores leave out

### 1. Calibration breaks when the world changes

Calibration error is 0.014 in the test period. From October the simulated economy worsens: the model predicts 12.4% bad and 15.0% go bad.

![Calibration](docs/img/calibration.png)

Rank ordering held (AUC 0.775) while the level did not. A lender who reads the score as a probability was misled; a lender who uses it to rank was not.

### 2. Requests that were never funded

45% of training-period requests were not funded and have no outcome. See [`run_reject_inference.py`](run_reject_inference.py).

![Reject inference](docs/img/reject_inference.png)

| Method | AUC, all applicants | Predicted bad rate, unfunded | True bad rate, unfunded |
|---|---|---|---|
| Funded loans only | 0.817 | 24.7% | 30.2% |
| Reweighted by 1 / P(funded) | 0.818 | 23.4% | 30.2% |
| Fuzzy augmentation | 0.821 | 23.9% | 30.2% |
| Fuzzy augmentation, odds doubled for declined | 0.822 | 32.2% | 30.2% |
| 5% of declines funded at random | 0.813 | 30.2% | 30.2% |
| Oracle: every outcome known | 0.826 | 28.8% | 30.2% |

- Ranking barely depends on the method. The funded-only model already ranks unfunded requests well.
- The level is wrong. Funded-only is 5.5 points too optimistic about declined applicants. Reweighting made it worse.
- Doubling the odds for declined applicants got close, but the factor of two is a guess. With a different truth it would be a different guess.
- The only method that gets the level right without a guess is real outcomes: 232 loans that lenders would not normally fund, at a 34% bad rate. That is the price of knowing.
- AUC on funded loans (0.761) understates AUC on all applicants (0.817). Funded loans are a narrower, harder-to-separate group.

### 3. Fair lending

The protected-class label is synthetic, lives in its own table, and is never a model input. See [`run_fairness.py`](run_fairness.py).

![AIR curve](docs/img/air_curve.png)

- At 60% approval the adverse impact ratio is 0.87 for the legacy score, 0.97 for a 3-input baseline and 0.86 for the challenger. Below 45% approval the challenger drops under the four-fifths rule of thumb.
- The disparity is not the model over-predicting risk for group B. In the riskiest fifth, group B is predicted 34% bad and observed 43%; group A is predicted 32% and observed 32%.
- A tempting input, the share of card spend at one neighbourhood store, predicts group membership with AUC 0.79 and adds nothing reliable to accuracy (+0.004, interval -0.003 to +0.010) while lowering the ratio from 0.89 to 0.86. It is a proxy and stays out.
- **A less discriminatory alternative exists.** Dropping one input, total deposits over 90 days, raises the ratio from 0.864 to 0.885 and costs 0.001 AUC.

![LDA](docs/img/lda_frontier.png)

### 4. Reasons for a decline

Each score is split into exact per-input contributions, grouped into 12 reason families, and turned into sentences. See [`run_reasons.py`](run_reasons.py) and [`reports/sample_notice.md`](reports/sample_notice.md).

Two things went wrong on the first attempt, and both are now tests:

- **Ungrouped reasons repeated themselves.** "Low balance" appeared three times under three input names.
- **A missing input produced a false reason.** For 1,327 test applicants (30%), pay-cycle timing was a top reason while no payday had been found at all. The notice would have said "the due date you chose falls well after your payday" to someone with no identifiable payday. Missing inputs now have their own wording: "We could not identify a regular payday in your account."

Monotone constraints also keep reasons honest. Without them, 0.4% of applicants in the top income quarter were given low income as a reason. With them, none were.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                 # 7 tests; simulates a small portfolio first
python run_transformer.py           # about 12 minutes on a laptop CPU; optional
python run_evaluation.py            # simulates the full portfolio on first run
python run_reject_inference.py
python run_fairness.py
python run_reasons.py
```

## Layout

| Path | What it does |
|---|---|
| [`scorelab/models.py`](scorelab/models.py) | Weight-of-evidence scorecard, gradient boosting with monotone constraints, isotonic calibration |
| [`scorelab/sequence.py`](scorelab/sequence.py) | Transaction transformer (52k parameters), masked-transaction pretraining, fine-tuning |
| [`scorelab/reject.py`](scorelab/reject.py) | Reweighting, fuzzy augmentation, exploration |
| [`scorelab/fairness.py`](scorelab/fairness.py) | Adverse impact ratio curves, proxy strength, calibration by group, search for a less discriminatory alternative |
| [`scorelab/reasons.py`](scorelab/reasons.py) | Contributions, reason families, member and lender wording |
| [`cashflow/`](cashflow) | Simulator, feature pipeline and metrics, shared with [cashflow-underwriting-features](https://github.com/pertain99/cashflow-underwriting-features) |
| [`reports/`](reports) | Every number in this README, as JSON |

## Limits

- The data is simulated, so the size of each effect is a property of the simulator. The method is the point.
- The transformer is small and CPU-trained on 64 tokens per request. A larger model with more data could do better; this test says it does not at this scale.
- The fair-lending measures here are a first screen. They are not legal advice and do not replace a compliance review.
