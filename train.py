#!/usr/bin/env python3
"""Fit the move model on the TRAINING dates only and write model.json (read by predict.py).

  python train.py [--out model.json] [--report]

* Data: data/historical_info/ + data/train_labels.csv. Nothing under evaluator/data is read.
* Rows: training rows whose info file is complete (pclose and VIX present). Grading files are
  always complete, so the 29 masked training dates are left out of the fit. Their labels are still
  used as realised history for later days (that history was public before those later days opened).
* Model (--model stack, the default): two L2-regularised logistic regressions, fitted with Newton's
  method in numpy on standardised features (missing values -> training median):
    1. a "market + realised volatility" model on Yahoo features only (STACK_YAHOO), fitted on the
       228 NSE days 2025-04-01..2026-03-02 in data/yahoo_history_train.csv plus all 97 training
       dates. These days come before the assignment period or are training dates; no test date is used.
    2. a small stacker on the complete 2026 training rows: logit(model 1) + log_iv, where log_iv is
       the stock's own option-implied volatility, which only exists from 2026.
  --model single is the earlier one-stage model on FEATURE_SETS[--features], kept for comparison.
* Features: picked by greedy forward selection on out-of-fold log-loss (see NOTES.md).
* Threshold: out-of-fold probabilities (10 folds of whole dates, averaged over 5 shuffles) are
  used to simulate 41-day test sets: draws of 41 training days whose move rate is 34.4% +/- 1%,
  the README's figure for the test days. The threshold is the one with the best median score whose
  simulated chance of precision > 0.60 is at least --min-pass. --threshold-method calm instead uses
  a simple calm-day reweighting with a minimum precision of --min-precision.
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


def calm_pr(prob, y, w, t):
    f = prob > t
    tp, fp = (w * (f & y)).sum(), (w * (f & ~y)).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (w * y).sum()
    return p, r, score_pr(p, r)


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


def bootstrap_curve(df, prob, n_days=41, target_rate=0.344, tol=0.01, n_boot=4000, seed=0):
    """Simulate test sets: draws of n_days training days (with replacement) whose move rate is
    within tol of target_rate (the README's test move rate). Out-of-fold TP/FP are summed over each
    draw. For each threshold on a grid it returns the pass chance (precision > 0.60), the median
    precision, recall and score, and the expected score counting a fail as 0."""
    y = df['moved'].to_numpy()
    u, inv = np.unique(df['date'].to_numpy(), return_inverse=True)
    grid = np.quantile(prob, np.linspace(0.40, 0.98, 117))
    flag = prob[:, None] > grid[None, :]
    TP = np.zeros((len(u), len(grid)))
    FP = np.zeros((len(u), len(grid)))
    np.add.at(TP, inv, flag & y[:, None])
    np.add.at(FP, inv, flag & ~y[:, None])
    POS = np.bincount(inv, weights=y.astype(float))
    N = np.bincount(inv).astype(float)
    rng = np.random.RandomState(seed)
    keep, got = [], 0
    while got < n_boot:
        d = rng.randint(len(u), size=(20000, n_days))
        d = d[np.abs(POS[d].sum(1) / N[d].sum(1) - target_rate) < tol]
        keep.append(d)
        got += len(d)
    d = np.vstack(keep)[:n_boot]
    cnt = np.zeros((n_boot, len(u)))
    np.add.at(cnt, (np.repeat(np.arange(n_boot), n_days), d.ravel()), 1)
    tp, fp, pos = cnt @ TP, cnt @ FP, cnt @ POS
    P = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    R = tp / pos[:, None]
    S = np.sqrt(1.0 / (0.75 / np.maximum(P, 1e-9) + 0.25 / np.maximum(R, 1e-9)))
    passed = P > 0.60
    return dict(grid=grid, pass_=passed.mean(0), P=np.median(P, 0), R=np.median(R, 0),
                S=np.median(S, 0), ES=(S * passed).mean(0))


def bootstrap_threshold(curve, min_pass):
    """Threshold with the best median score among those whose simulated pass chance >= min_pass.
    The pass chance is smoothed over neighbouring thresholds so grid noise does not pick a lucky point."""
    k = np.convolve(curve['pass_'], np.ones(5) / 5, mode='same')
    ok = np.where(k >= min_pass)[0]
    if not len(ok):
        ok = [int(np.argmax(k))]
    j = max(ok, key=lambda i: curve['S'][i])
    return j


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
# stage 1 of the stacked model: the first five were picked by greedy selection on the 2025 history
# alone; the rest are the Yahoo features of the 'select' set
STACK_YAHOO = ['u_s_range_ewm5', 'u_ivix_rel20', 'u_nifty_ret1', 'u_s_mm_ewm20', 'u_s_rv20',
               'u_s_mm_ewm5', 'u_bank_range1', 'u_usvix_chg1', 'u_nifty_range1',
               # results calendar: reporting on D, or after the previous session's close
               'u_s_earn_d', 'u_s_earn_prev']
STACK_FINAL = ['ylogit', 'log_iv']


def load_yahoo_rows():
    """Stage-1 training rows: the 2025 history plus every 2026 training date (Yahoo features only)."""
    H = pd.read_csv(os.path.join(HERE, 'data', 'yahoo_history_train.csv'), dtype={'date': str, 'name': str})
    H = F.transform_user(H, keep=['moved'])
    H['moved'] = H['moved'].astype(str).str.lower().eq('true')
    lab = pd.read_csv(os.path.join(HERE, 'data', 'train_labels.csv'), dtype={'date': str, 'name': str})
    lab['moved'] = lab['moved'].astype(str).str.lower().eq('true')
    U = F.load_user(os.path.join(HERE, 'user_historical_info.csv')).merge(lab[['date', 'name', 'moved']],
                                                                         on=['date', 'name'])
    return pd.concat([H, U], ignore_index=True)


class Stacked:
    def __init__(self, yrows, l2=10.0):
        self.yrows, self.l2 = yrows, l2

    def fit(self, df, y, hold=()):
        tr = self.yrows[~self.yrows['date'].isin(set(hold))]
        self.ym = Model(STACK_YAHOO, self.l2).fit(tr, tr['moved'].to_numpy())
        self.fm = Model(STACK_FINAL, 1.0).fit(self._with_ylogit(df), y)
        return self

    def _with_ylogit(self, df):
        d = df.copy()
        p = np.clip(self.ym.predict(d), 1e-6, 1 - 1e-6)
        d['ylogit'] = np.log(p / (1 - p))
        return d

    def predict(self, df):
        return self.fm.predict(self._with_ylogit(df))


def oof_stacked(df, yrows, l2, k=10, seed=0):
    """Out-of-fold for the stacked model: held-out dates are removed from BOTH stages' training."""
    prob = np.full(len(df), np.nan)
    y = df['moved'].to_numpy()
    for hold in date_folds(df['date'], k, seed):
        te = df['date'].isin(hold).to_numpy()
        prob[te] = Stacked(yrows, l2).fit(df[~te], y[~te], hold=hold).predict(df[te])
    return prob


def part(m):
    return dict(features=m.feats, median=m.median, mean=m.mean, std=m.std,
                intercept=float(m.beta[0]), coef=dict(zip(m.feats, map(float, m.beta[1:]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'model.json'))
    ap.add_argument('--model', default='stack', choices=['stack', 'single'])
    ap.add_argument('--features', default='select', choices=sorted(FEATURE_SETS), help='--model single only')
    ap.add_argument('--l2', type=float, default=10.0)
    ap.add_argument('--min-precision', type=float, default=0.64,
                    help='--threshold-method calm: minimum calm-reweighted out-of-fold precision')
    ap.add_argument('--threshold-method', default='bootstrap', choices=['bootstrap', 'calm'])
    ap.add_argument('--min-pass', type=float, default=0.90,
                    help='bootstrap: minimum simulated chance that test precision > 0.60')
    ap.add_argument('--report', action='store_true', help='compare single-model feature sets / l2 first')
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

    if a.model == 'stack':
        yrows = load_yahoo_rows()
        print('stage-1 rows %d on %d dates (%.1f%% moved)' % (len(yrows), yrows['date'].nunique(), 100 * yrows['moved'].mean()))
        prob = np.mean([oof_stacked(df, yrows, a.l2, seed=s) for s in range(5)], axis=0)
    else:
        feats = FEATURE_SETS[a.features]
        prob = np.mean([oof(df, feats, a.l2, seed=s) for s in range(5)], axis=0)
    print('out-of-fold AUC %.3f' % auc(prob, y))

    w, lam = calm_weights(df)
    tc = best_threshold(prob, y, a.min_precision, w)[0]
    cv = bootstrap_curve(df, prob)
    j = bootstrap_threshold(cv, a.min_pass)
    print('simulated 41-day test sets at a 34.4% move rate (threshold: pass chance, median P / R / score, E[score, fail=0]):')
    for i in range(0, len(cv['grid']), 8):
        print('  %s t=%.3f  pass %.2f  P %.3f  R %.3f  S %.3f  E %.3f' % ('*' if i == j else ' ', cv['grid'][i], cv['pass_'][i],
              cv['P'][i], cv['R'][i], cv['S'][i], cv['ES'][i]))
    print('  bootstrap pick (pass chance >= %.2f): t=%.3f  pass %.2f  P %.3f  R %.3f  S %.3f  E %.3f'
          % (a.min_pass, cv['grid'][j], cv['pass_'][j], cv['P'][j], cv['R'][j], cv['S'][j], cv['ES'][j]))
    t = float(cv['grid'][j]) if a.threshold_method == 'bootstrap' else tc
    boot = dict(min_pass=a.min_pass, pass_chance=float(cv['pass_'][j]), precision=float(cv['P'][j]),
                recall=float(cv['R'][j]), score=float(cv['S'][j]), expected_score=float(cv['ES'][j]))
    p, r, s = calm_pr(prob, y, w, t)
    p0, r0, s0 = pr_at(prob, y, t)[:3]
    print('chosen: model=%s threshold=%.4f via %s (calm-only rule gives %.4f); %d of %d rows flagged'
          % (a.model, t, a.threshold_method, tc, int((prob > t).sum()), len(y)))
    print('  out-of-fold, as is          precision %.3f recall %.3f score %.3f' % (p0, r0, s0))
    print('  out-of-fold, calm-weighted  precision %.3f recall %.3f score %.3f  (lambda %.2f)' % (p, r, s, lam))

    if a.model == 'stack':
        m = Stacked(yrows, a.l2).fit(df, y)
        out = dict(kind='stack', stage1=part(m.ym), final=part(m.fm))
    else:
        out = dict(kind='single', final=part(Model(FEATURE_SETS[a.features], a.l2).fit(df, y)))
    out.update(threshold=t, l2=a.l2, threshold_method=a.threshold_method,
               oof=dict(auc=float(auc(prob, y)), precision=p0, recall=r0, score=s0),
               oof_calm=dict(precision=p, recall=r, score=s, lam=lam),
               bootstrap=boot if a.threshold_method == 'bootstrap' else None)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
