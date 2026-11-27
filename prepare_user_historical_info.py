#!/usr/bin/env python3
"""Build user_historical_info.csv: extra per-(date, name) features from public daily market data.

  python prepare_user_historical_info.py [--dates data/all_dates.txt] [--names data/n50_names.txt]
                                         [--out user_historical_info.csv]

Source: Yahoo Finance daily bars via the `yfinance` package (internet needed to run this script,
not predict.py).

NO LOOK-AHEAD: every value in a row dated D comes from the latest daily bar dated STRICTLY BEFORE D
in that market's local calendar:
  * Indian bars (Nifty, Bank Nifty, India VIX, the stocks): the previous NSE session (closed 15:30
    IST on D-1 or earlier).
  * US bars (S&P 500, Nasdaq, CBOE VIX): the US session dated D-1 or earlier. It closes at
    16:00 New York time, which is 01:30-02:30 IST on D, before the 09:15 IST open.
  * Asian bars (Nikkei, Hang Seng): the session dated D-1 or earlier. Day D's own session is
    excluded even though it opens before 09:15 IST.
  * USD/INR and crude oil futures: the bar dated D-1 or earlier.
Nothing from day D itself is used. Columns are prefixed u_.
"""
import argparse
import csv
import math

import numpy as np
import pandas as pd

MARKET = {            # column prefix -> Yahoo symbol
    'spx': '^GSPC', 'ndx': '^IXIC', 'usvix': '^VIX',
    'nifty': '^NSEI', 'bank': '^NSEBANK', 'ivix': '^INDIAVIX',
    'n225': '^N225', 'hsi': '^HSI', 'inr': 'USDINR=X', 'crude': 'CL=F',
}
START = '2025-01-01'


def yahoo_symbol(name):
    return name + '.NS'


def download(symbols, end):
    import yfinance as yf
    raw = yf.download(symbols, start=START, end=end, progress=False, auto_adjust=False,
                      group_by='ticker', threads=True)
    out = {}
    for s in symbols:
        try:
            d = raw[s][['Open', 'High', 'Low', 'Close']].dropna(subset=['Close']).copy()
        except KeyError:
            d = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close'])
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        out[s] = d[~d.index.duplicated(keep='last')].sort_index()
    return out


def series_features(d, kind):
    """Features computed on each bar t from bars <= t (later shifted to 'strictly before D')."""
    c, h, l = d['Close'], d['High'], d['Low']
    r = np.log(c / c.shift(1))
    f = pd.DataFrame(index=d.index)
    if kind == 'level':                       # volatility indices: the level itself matters
        f['lvl'] = c
        f['chg1'] = r
        f['rel20'] = c / c.rolling(20, min_periods=5).mean()
    else:
        f['ret1'] = r
        f['absret1'] = r.abs()
        f['rv10'] = r.rolling(10, min_periods=5).std()
    if kind == 'index':
        f['range1'] = (h - l) / c.shift(1)
    if kind == 'stock':
        pc = c.shift(1)
        move = np.maximum(h - pc, pc - l) / pc
        f['rv20'] = r.rolling(20, min_periods=10).std()
        f['rv60'] = r.rolling(60, min_periods=20).std()
        f['mm_ewm5'] = move.ewm(halflife=5, min_periods=3).mean()
        f['mm_ewm20'] = move.ewm(halflife=20, min_periods=10).mean()
        f['moved_frac20'] = (move > 0.02).astype(float).rolling(20, min_periods=10).mean()
        f['range_ewm5'] = ((h - l) / pc).ewm(halflife=5, min_periods=3).mean()
        f['ret5'] = np.log(c / c.shift(5))
        f['ret20'] = np.log(c / c.shift(20))
        f['close'] = c
    return f


def as_of(f, dates):
    """For each target date D, the row of f with the latest index strictly before D."""
    idx = f.index.values
    pos = np.searchsorted(idx, dates.values, side='left') - 1   # strictly earlier bar
    out = f.iloc[np.clip(pos, 0, None)].copy()
    out[pos < 0] = np.nan
    out.index = dates
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()
    D = pd.DatetimeIndex(pd.to_datetime(dates))
    end = (D.max() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    bars = download(list(MARKET.values()) + [yahoo_symbol(n) for n in names], end)

    mkt = pd.DataFrame(index=D)
    for pre, sym in MARKET.items():
        kind = 'level' if pre in ('usvix', 'ivix') else ('index' if pre in ('nifty', 'bank') else 'other')
        f = as_of(series_features(bars[sym], kind), D)
        f.columns = ['u_%s_%s' % (pre, c) for c in f.columns]
        mkt = mkt.join(f)
        print('%-6s %-10s %4d bars, %d/%d dates covered' % (pre, sym, len(bars[sym]), f.notna().any(axis=1).sum(), len(D)))
    # dispersion across the 50 stocks' recent returns (an index-free "how jumpy is the market")
    stock_f = {}
    for n in names:
        b = bars[yahoo_symbol(n)]
        stock_f[n] = as_of(series_features(b, 'stock'), D) if len(b) else None
        if not len(b):
            print('WARN no Yahoo data for', n)
    rets = pd.DataFrame({n: f['ret1'] for n, f in stock_f.items() if f is not None})
    mkt['u_xs_absret_med'] = rets.abs().median(axis=1)
    mkt['u_xs_ret_std'] = rets.std(axis=1)

    cols = None
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        for n in names:
            sf = stock_f[n]
            block = mkt.copy()
            if sf is not None:
                block = block.join(sf.add_prefix('u_s_'))
            if cols is None:
                cols = list(block.columns)
                w.writerow(['date', 'name'] + cols)
            block = block.reindex(columns=cols)
            for d, row in zip(dates, block.itertuples(index=False)):
                w.writerow([d, n] + ['' if (v is None or (isinstance(v, float) and not math.isfinite(v))) else '%.6g' % v for v in row])
    print('wrote %s: %d dates x %d names, %d feature columns' % (a.out, len(dates), len(names), len(cols)))


if __name__ == '__main__':
    main()
