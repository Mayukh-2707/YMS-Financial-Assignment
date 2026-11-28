# NOTES

## Summary

A two-stage logistic regression predicts the chance that a stock leaves the ±2% band. Stage 1
models market-wide and realised volatility from Yahoo Finance daily bars. Stage 2 combines that
with the stock's own option-implied volatility. A stock is flagged when its probability exceeds a
threshold. The threshold is chosen by simulating test sets drawn from the training days, so that
precision stays above 0.60 in at least 90% of them.

| Files | Role |
|---|---|
| `prepare_user_historical_info.py` → `user_historical_info.csv` | Extra features (Yahoo daily bars, results calendar) for all 138 dates |
| `features.py` | Builds every feature for day D from files dated ≤ D (shared by training and prediction) |
| `train.py` → `model.json` | Fits the model on the training dates only and chooses the threshold |
| `predict.py` | Grading entry point. Loads `model.json`; falls back to an implied-volatility rule if anything fails |
| `data/yahoo_history_train.csv` | Training only: Yahoo features and labels for 228 NSE days before the assignment period |

To rebuild everything:

```
pip install -r requirements.txt
python prepare_user_historical_info.py     # needs internet; writes the two CSVs
python train.py                            # writes model.json
python evaluator/run_evaluation.py .       # practice run on the training dates
```

## Features

**From the info files** (`features.py`):
- `log_iv`: log of `vix / 100 / sqrt(252)`, the option-implied daily standard deviation. It is
  the strongest single feature (AUC 0.70).
- Also built and tested: VIX trend ratios, z-scores, yesterday's range and close position,
  turnover against its 20-day median, market-wide medians, and each stock's realised daily moves.
  The realised moves are rebuilt from consecutive info files: `phi`/`plo` of day Y and `pclose` of
  the previous day X give X's move. They match `train_labels.csv` exactly. A pair of files is used
  only when no weekday falls between them, because `vix_asof` can skip trading days that have no
  VIX file.

**From `user_historical_info.csv`** (Yahoo daily bars from January 2025 onwards). Every value for
date D comes from the latest bar **strictly before D** in that market's own calendar:
- Indian bars (stocks, Nifty, Bank Nifty, India VIX): the previous NSE session. Check: Yahoo's
  close equals the info file's `pclose` on 99.1% of rows. The rest are TRENT, where Yahoo
  split-adjusted older bars by a constant factor, so returns are unaffected.
- US bars (S&P 500, Nasdaq, CBOE VIX): the session dated D−1. It closes at about 01:30–02:30 IST
  on D, before the 09:15 open.
- Nikkei, Hang Seng, USD/INR, crude oil: the bar dated D−1 or earlier.
- Results calendar (`yfinance` earnings dates, 49 of 50 stocks; JIOFIN has none):
  - `u_s_earn_d`: results scheduled for D.
  - `u_s_earn_prev`: results dated from the previous session to D−1, i.e. after the close or at
    the weekend.

  Listed companies must notify the exchange of the results board-meeting date in advance, so this
  is known before the open. Caveat: Yahoo shows the actual date, so a last-minute reschedule would
  make the flag slightly optimistic.

## Model

- **Stage 1.** L2 logistic regression on 11 Yahoo features: the stock's recent typical move
  (weighted averages over 5 and 20 days), the stock's 20-day realised volatility and range, India
  VIX against its 20-day mean, the overnight CBOE VIX change, yesterday's Nifty return and range,
  yesterday's Bank Nifty range, and the two earnings flags.
  - It is fitted on 16,250 rows: the 228 NSE days from 2025-04-01 to 2026-03-02, plus all 97
    training dates.
  - The 2025 labels come from Yahoo's own high and low against the previous close. They agree
    with the official labels on 99.96% of the 2026 training rows.
  - No assignment test date is used.
- **Stage 2.** Logistic regression on `logit(stage 1)` and `log_iv`. It is fitted on the 3,382
  complete 2026 training rows. The 29 masked training dates are left out, because grading files
  are always complete.
- Missing values are replaced by the training median. Features are standardised. Both stages are
  fitted with Newton's method in numpy, and the parameters live in `model.json`.

## Tuning without the test dates

- **Validation.** 10-fold cross-validation with whole dates held out, averaged over 5 shuffles.
  In the stacked model, held-out dates are removed from **both** stages. Test dates are drawn at
  random from the same period, so date-held-out folds are a fair stand-in.
- **Feature selection.** Greedy forward selection on out-of-fold log-loss. Stage 1's market
  features were selected on the 2025 history alone. Every candidate was re-checked on fold seeds
  not used for selection, and with a walk-forward split (train on earlier dates, predict later).
- **Threshold.** Moves cluster by day: daily move rates range from 8% to 94%. With only 41 test
  days, precision therefore varies a lot with which days are drawn. `train.py` simulates 4,000
  test sets of 41 training days whose move rate is 34.4% ± 1%, the README's figure for the test
  days, using the out-of-fold probabilities. It picks the threshold with the best median score
  whose simulated chance of precision > 0.60 is at least 90%. The result is t = 0.581, with a
  simulated median precision of 0.651, recall of 0.345 and score of 0.729.

| Version (git tag) | Simulated pass chance | Median score | Expected score (fail = 0) |
|---|---|---|---|
| `baseline-v1`: one-stage model, plain threshold | ~0.82 | 0.725 | ~0.60 |
| `baseline-v1` model with the bootstrap threshold | 0.92 | 0.653 | 0.603 |
| `model-v2`: + stage 1 with 2025 history | 0.91 | 0.696 | 0.632 |
| `model-v3`: + earnings flags (**submitted**) | 0.92 | 0.728 | 0.672 |

`model-v3` was chosen from these training-only numbers.

## Test-date check (run once, after the model was final)

`python evaluator/run_evaluation.py . --data evaluator/data` was run once for each tagged version,
only to verify. Nothing was changed or selected based on it.

| Version | Precision | Recall | Score | Result |
|---|---|---|---|---|
| `baseline-v1` | 0.564 | 0.343 | 0.697 | FAIL |
| `model-v2` | 0.628 | 0.303 | 0.704 | PASS |
| `model-v3` | **0.630** | **0.385** | **0.737** | **PASS** |

These results match the simulation. The plain threshold failed, as predicted. Resampling the test
days gives a 90% precision range of 0.57–0.69 for `model-v3`, so the margin over 0.60 is real but
not large.

## What did not work

- **All 24 info-file features in one model:** worse than a small subset (score 0.709 vs 0.745 at
  the same precision bar).
- **Regressing the move size** (ridge on log max move) instead of the yes/no label: no gain.
- **`hist_n`** (number of past days on record): it looked predictive only because early 2026 was
  more volatile, and it is always larger at grading time. Dropped.
- **Larger stage-1 sets** (adding India VIX level, CBOE VIX level, VIX ratios): slightly lower
  scores.
- **A stage 1 built from the 2025-selected features alone**, without the 2026 ones: worse.
- **Gradient boosting:** not used. With 68 complete training days the risk of overfitting is high,
  and the effects look additive in log-odds.
- **The plain calm-day threshold** (best score at 0.64 reweighted precision): too close to the bar.
  The bootstrap threshold replaced it.
