#!/usr/bin/env python3
"""Fit the move model on the TRAINING dates only and write model.json (read by predict.py).

  python train.py [--out model.json] [--report]

* Data: data/historical_info/ + data/train_labels.csv. Nothing under evaluator/data is read.
* Rows: training rows whose info file is complete (pclose and VIX present). Grading files are
  always complete, so the 29 masked training dates are left out of the fit. Their labels are still
  used as realised history for later days (that history was public before those later days opened).
* Model: L2-regularised logistic regression on standardised features, with missing values replaced
  by the training median. It is fitted with Newton's method in numpy.
* Features: a small set picked by greedy forward selection on out-of-fold log-loss (see NOTES.md).
* Threshold: chosen from out-of-fold probabilities, with whole dates held out in each fold. The
  README says the test days are calmer (34% of rows move, against 41% in training). To mimic that,
  each training day is reweighted by exp(-lambda * its move rate), with lambda set so the weighted
  move rate is 34%. The threshold is the one with the best reweighted score whose reweighted
  precision is at least --min-precision.
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

import features as F

HERE = os.path.dirname(os.path.abspath(__file__))


def load_training():
    info = F.load_info(os.path.join(HERE, 'data', 'historical_info'))
    lab = pd.read_csv(os.path.join(HERE, 'data', 'train_labels.csv'), dtype={'date': str, 'name': str})
    realized = F.merge_realized(F.realized_from_info(info), F.realized_from_labels(lab))
    X = F.build_features(info, realized)
    X = F.add_user(X, F.load_user(os.path.join(HERE, 'user_historical_info.csv')))
    lab['moved'] = lab['moved'].astype(str).str.lower().eq('true')
    X = X.merge(lab[['date', 'name', 'moved', 'max_move_pct']], on=['date', 'name'])
    return X[X['complete']].reset_index(drop=True)


# ---------------------------------------------------------------- model
def fit_logreg(X, y, l2=1.0, w=None, iters=50):
    """Newton-IRLS for L2 logistic regression. X already standardised; intercept unpenalised."""
    n, k = X.shape
    A = np.hstack([np.ones((n, 1)), X])
    w = np.ones(n) if w is None else w
    beta = np.zeros(k + 1)
    pen = np.full(k + 1, l2)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-A @ beta))
        g = A.T @ (w * (p - y)) + pen * beta
        H = (A * (w * p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


class Model:
    def __init__(self, feats, l2=1.0):
        self.feats, self.l2 = list(feats), l2

    def _design(self, df):
        Z = df[self.feats].astype(float).copy()
        Z = Z.fillna(pd.Series(self.median))
        return ((Z - pd.Series(self.mean)) / pd.Series(self.std)).to_numpy()

    def fit(self, df, y, w=None):
        Z = df[self.feats].astype(float)
        self.median = Z.median().to_dict()
        Z = Z.fillna(Z.median())
        self.mean, self.std = Z.mean().to_dict(), Z.std().replace(0, 1).to_dict()
        self.beta = fit_logreg(self._design(df), np.asarray(y, float), self.l2, w)
        return self

    def predict(self, df):
        return 1.0 / (1.0 + np.exp(-(self.beta[0] + self._design(df) @ self.beta[1:])))


# ---------------------------------------------------------------- evaluation
def score_pr(p, r):
    return 0.0 if p <= 0 or r <= 0 else math.sqrt(1.0 / (0.75 / p + 0.25 / r))


def pr_at(prob, y, t):
    flag = prob > t
    tp = int((flag & y).sum())
    fp = int((flag & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / y.sum() if y.sum() else 0.0
    return prec, rec, score_pr(prec, rec), int(flag.sum())


def date_folds(dates, k, seed):
    u = np.array(sorted(set(dates)))
    rng = np.random.RandomState(seed)
    rng.shuffle(u)
    return [set(u[i::k]) for i in range(k)]


def oof(df, feats, l2, k=10, seed=0):
    prob = np.full(len(df), np.nan)
    y = df['moved'].to_numpy()
    for hold in date_folds(df['date'], k, seed):
        te = df['date'].isin(hold).to_numpy()
        m = Model(feats, l2).fit(df[~te], y[~te])
        prob[te] = m.predict(df[te])
    return prob


def walk_forward(df, feats, l2, first_frac=0.5):
    """Expanding window: train on dates before each block of ~10 dates, predict the block."""
    dates = sorted(df['date'].unique())
    start = int(len(dates) * first_frac)
    prob = np.full(len(df), np.nan)
    y = df['moved'].to_numpy()
    for i in range(start, len(dates), 10):
        block = set(dates[i:i + 10])
        tr = (df['date'] < dates[i]).to_numpy()
        te = df['date'].isin(block).to_numpy()
        prob[te] = Model(feats, l2).fit(df[tr], y[tr]).predict(df[te])
    return prob


def auc(prob, y):
    r = pd.Series(prob).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def best_threshold(prob, y, min_prec, w=None):
    """Best (threshold, score, precision, recall, n_flagged) with precision >= min_prec, optionally row-weighted."""
    w = np.ones(len(y)) if w is None else w
    best = None
    for t in np.quantile(prob, np.linspace(0.30, 0.995, 400)):
        f = prob > t
        tp, fp = (w * (f & y)).sum(), (w * (f & ~y)).sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (w * y).sum()
        s = score_pr(p, r)
        if p >= min_prec and (best is None or s > best[1]):
            best = (float(t), s, p, r, int(f.sum()))
    return best


def calm_weights(df, target_rate=0.344):
    """Per-row weights exp(-lam * day move rate), with lam set so the weighted move rate = target_rate."""
    y = df['moved'].to_numpy()
    rate = df.groupby('date')['moved'].transform('mean').to_numpy()
    lo, hi = 0.0, 50.0
    for _ in range(60):
        lam = (lo + hi) / 2
        w = np.exp(-lam * rate)
        lo, hi = (lam, hi) if (w * y).sum() / w.sum() > target_rate else (lo, lam)
    return w, lam


FEATURE_SETS = {
    'iv_only': ['log_iv'],
    'core': ['log_iv', 'log_ewm_move_3', 'log_ewm_move_10', 'log_prev_range', 'zscore',
             'mkt_log_iv', 'mkt_frac_last_moved'],
    # best set using the info files only (phase 1 features)
    'select_info': ['log_iv', 'log_ewm_move_3', 'mkt_vix_ratio_1m', 'log_ewm_range_5'],
    # best set once user_historical_info.csv (Yahoo daily bars, strictly before D) is added
    'select': ['u_s_mm_ewm5', 'u_ivix_rel20', 'log_iv', 'u_bank_range1', 'u_usvix_chg1',
               'u_nifty_range1'],
    'all': F.FEATURES,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'model.json'))
    ap.add_argument('--features', default='select', choices=sorted(FEATURE_SETS))
    ap.add_argument('--l2', type=float, default=10.0)
    ap.add_argument('--min-precision', type=float, default=0.64,
                    help='minimum precision on the calm-reweighted out-of-fold rows')
    ap.add_argument('--report', action='store_true', help='compare feature sets / l2 before fitting')
    a = ap.parse_args()

    df = load_training()
    y = df['moved'].to_numpy()
    print('training rows %d on %d dates, %.1f%% moved' % (len(df), df['date'].nunique(), 100 * y.mean()))

    if a.report:
        print('%-8s %6s %6s %6s | %s' % ('set', 'l2', 'auc', 'wf_auc', 'best score at oof precision>=%.2f (t, score, P, R, n)' % a.min_precision))
        for name, feats in FEATURE_SETS.items():
            for l2 in (1.0, 10.0, 100.0):
                pr = np.mean([oof(df, feats, l2, seed=s) for s in range(3)], axis=0)
                wf = walk_forward(df, feats, l2)
                ok = ~np.isnan(wf)
                bt = best_threshold(pr, y, a.min_precision)
                print('%-8s %6g %6.3f %6.3f | %s' % (name, l2, auc(pr, y), auc(wf[ok], y[ok]),
                                                    '%.3f %.3f %.3f %.3f %d' % bt if bt else '-'))

    feats = FEATURE_SETS[a.features]
    prob = np.mean([oof(df, feats, a.l2, seed=s) for s in range(5)], axis=0)
    w, lam = calm_weights(df)
    t, s, p, r, n = best_threshold(prob, y, a.min_precision, w)
    _, p0, r0, s0 = (None,) + pr_at(prob, y, t)[:3]
    print('chosen: features=%s l2=%g threshold=%.4f (%d of %d rows flagged)' % (a.features, a.l2, t, n, len(y)))
    print('  out-of-fold, as is          precision %.3f recall %.3f score %.3f' % (p0, r0, s0))
    print('  out-of-fold, calm-weighted  precision %.3f recall %.3f score %.3f  (lambda %.2f)' % (p, r, s, lam))

    m = Model(feats, a.l2).fit(df, y)
    out = dict(features=feats, median=m.median, mean=m.mean, std=m.std,
               intercept=float(m.beta[0]), coef=dict(zip(feats, map(float, m.beta[1:]))),
               threshold=t, l2=a.l2, min_precision=a.min_precision,
               oof=dict(precision=p0, recall=r0, score=s0),
               oof_calm=dict(precision=p, recall=r, score=s, lam=lam))
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
