#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from the previous close.

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Writes <out-dir>/<YYYYMMDD>.predictions.csv (name,prediction), one row per stock in that day's info
file.

Model: model.json, fitted by train.py on the training dates only. It is either one logistic
regression ("single") or two stacked ones ("stack": a market + realised-volatility model on the
Yahoo features, whose logit feeds a final model together with the stock's implied volatility). Features
come from features.py, using only info files dated <= --date and user rows dated <= --date. A
missing feature value is replaced by its training median. If anything fails, it falls back to a
simple implied-volatility rule so that the date still gets a full prediction file.
"""
import argparse
import csv
import json
import math
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
FALLBACK_DAILY_VOL = 0.0215   # implied daily sd above which the fallback rule flags a move


def write(out_dir, date, rows):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'prediction'])
        for name, flag in rows:
            w.writerow([name, 'True' if flag else 'False'])


def read_today(hist_dir, date):
    with open(os.path.join(hist_dir, date + '_n50.info.csv'), newline='') as f:
        return list(csv.DictReader(f))


def fallback(today):
    rows = []
    for r in today:
        try:
            iv = float(r['vix']) / 100 / math.sqrt(252)
        except (TypeError, ValueError):
            iv = 0.0
        rows.append((r['name'], iv > FALLBACK_DAILY_VOL))
    return rows


def model_predict(a, today):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, HERE)
    import features as F

    with open(os.path.join(HERE, 'model.json')) as f:
        m = json.load(f)
    feat = F.features_for_date(a.historical_info, a.date, a.user_historical_info)
    feat = feat.set_index('name')

    def logit(part):
        z = pd.Series(part['intercept'], index=feat.index)
        for c in part['features']:
            v = feat[c].astype(float) if c in feat.columns else pd.Series(np.nan, index=feat.index)
            v = v.fillna(part['median'][c])
            z = z + part['coef'][c] * (v - part['mean'][c]) / part['std'][c]
        return z

    if m.get('kind') == 'stack':
        # stage 1: market + realised-volatility model; its logit is an input of the final model
        feat['ylogit'] = logit(m['stage1']).clip(-13.8, 13.8)   # same clipping as in training
    prob = 1.0 / (1.0 + np.exp(-logit(m['final'])))
    flags = (prob > m['threshold']).to_dict()
    return [(r['name'], bool(flags.get(r['name'], False))) for r in today]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    today = read_today(a.historical_info, a.date)
    try:
        rows = model_predict(a, today)
    except Exception:
        traceback.print_exc()
        print('predict.py: model failed for %s, using the fallback rule' % a.date, file=sys.stderr)
        rows = fallback(today)
    write(a.out_dir, a.date, rows)


if __name__ == '__main__':
    main()
