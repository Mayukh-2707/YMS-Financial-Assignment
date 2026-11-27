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
  * Earnings flags (u_s_earn_d, u_s_earn_prev): from the stock's quarterly results calendar.
    Results dates are announced to the exchange in advance (a board-meeting notice), so whether a
    stock reports on D, or reported after the previous session's close, is known before 09:15 on D.
Nothing from day D's trading is used. Columns are prefixed u_.

It also writes data/yahoo_history_train.csv: the same features for the NSE days from 2025-04-01 up
to the day before the first assignment date, plus that day's 2% label computed from Yahoo's
high/low. train.py uses it as extra training history. It contains no assignment dates, so no test
date is involved, and predict.py never reads it.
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


def download_earnings(names):
    """Quarterly results dates per stock from Yahoo (local IST dates). A company must tell the
    exchange its results board-meeting date in advance, so the date is public before it happens."""
    import yfinance as yf
    out = {}
    for n in names:
        try:
            e = yf.Ticker(yahoo_symbol(n)).get_earnings_dates(limit=24)
            idx = pd.DatetimeIndex([]) if e is None else pd.DatetimeIndex(e.index)
            if idx.tz is not None:
                idx = idx.tz_convert('Asia/Kolkata').tz_localize(None)
            out[n] = pd.DatetimeIndex(sorted(set(idx.normalize())))
        except Exception as ex:   # no data for this stock: its flags stay 0
            print('WARN no earnings dates for %s (%s)' % (n, type(ex).__name__))
            out[n] = pd.DatetimeIndex([])
    print('earnings dates: %d of %d stocks covered' % (sum(len(v) > 0 for v in out.values()), len(names)))
    return out


def build_table(bars, names, D, verbose=False, earnings=None):
    """Long DataFrame (date, name, u_* columns) for target dates D, each from bars strictly before D
    (earnings flags: from the published results calendar)."""
    mkt = pd.DataFrame(index=D)
    for pre, sym in MARKET.items():
        kind = 'level' if pre in ('usvix', 'ivix') else ('index' if pre in ('nifty', 'bank') else 'other')
        f = as_of(series_features(bars[sym], kind), D)
        f.columns = ['u_%s_%s' % (pre, c) for c in f.columns]
        mkt = mkt.join(f)
        if verbose:
            print('%-6s %-10s %4d bars, %d/%d dates covered' % (pre, sym, len(bars[sym]), f.notna().any(axis=1).sum(), len(D)))
    stock_f = {}
    for n in names:
        b = bars[yahoo_symbol(n)]
        stock_f[n] = as_of(series_features(b, 'stock'), D) if len(b) else None
        if not len(b):
            print('WARN no Yahoo data for', n)
    # dispersion across the 50 stocks' latest returns (an index-free "how jumpy is the market")
    rets = pd.DataFrame({n: f['ret1'] for n, f in stock_f.items() if f is not None})
    mkt['u_xs_absret_med'] = rets.abs().median(axis=1)
    mkt['u_xs_ret_std'] = rets.std(axis=1)
    # previous NSE session before each D (for the earnings window)
    nse = bars['^NSEI'].index.values
    pos = np.searchsorted(nse, D.values, side='left') - 1
    prev_session = pd.DatetimeIndex(np.where(pos >= 0, nse[np.clip(pos, 0, None)], D.values - np.timedelta64(1, 'D')))
    blocks = []
    for n in names:
        blk = mkt.copy()
        if stock_f[n] is not None:
            blk = blk.join(stock_f[n].add_prefix('u_s_'))
        if earnings is not None:
            ed = earnings.get(n, pd.DatetimeIndex([])).values
            # results scheduled for D itself, and results dated from the previous session up to
            # D-1 (after-close or weekend announcements that the market first trades on D)
            blk['u_s_earn_d'] = np.isin(D.values, ed).astype(float)
            lo = np.searchsorted(ed, prev_session.values, side='left')
            hi = np.searchsorted(ed, D.values, side='left')
            blk['u_s_earn_prev'] = (hi > lo).astype(float)
        blk.insert(0, 'name', n)
        blk.insert(0, 'date', blk.index.strftime('%Y%m%d'))
        blocks.append(blk)
    out = pd.concat(blocks, ignore_index=True)
    cols = ['date', 'name'] + sorted(c for c in out.columns if c.startswith('u_'))
    return out.reindex(columns=cols)


def yahoo_labels(bars, names, D):
    """TRAINING ONLY: the 2% label of day D from Yahoo's own bar of D (high/low vs previous close)."""
    rows = []
    for n in names:
        b = bars[yahoo_symbol(n)]
        if not len(b):
            continue
        pc = b['Close'].shift(1)
        mv = pd.DataFrame({'up': b['High'] / pc - 1, 'dn': 1 - b['Low'] / pc}).reindex(D)
        mv['date'] = D.strftime('%Y%m%d')
        mv['name'] = n
        rows.append(mv)
    lab = pd.concat(rows, ignore_index=True).dropna()
    lab['max_move_pct'] = 100 * np.maximum(lab['up'], lab['dn'])
    lab['moved'] = lab['max_move_pct'] > 2.0
    return lab[['date', 'name', 'moved', 'max_move_pct']]


def write_csv(df, path):
    df.to_csv(path, index=False, float_format='%.6g')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    ap.add_argument('--history-out', default='data/yahoo_history_train.csv',
                    help='TRAINING ONLY: Yahoo features + labels for NSE days before the first date '
                         'in --dates (from 2025-04-01), used by train.py. Empty string to skip.')
    ap.add_argument('--no-earnings', dest='earnings', action='store_false',
                    help='skip the earnings-date flags')
    a = ap.parse_args()
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()
    D = pd.DatetimeIndex(pd.to_datetime(dates))
    end = (D.max() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    bars = download(list(MARKET.values()) + [yahoo_symbol(n) for n in names], end)
    earnings = download_earnings(names) if a.earnings else None

    table = build_table(bars, names, D, verbose=True, earnings=earnings)
    table = table.drop(columns=[]).sort_values(['date', 'name'], kind='stable')
    write_csv(table, a.out)
    print('wrote %s: %d dates x %d names, %d feature columns' % (a.out, len(dates), len(names), table.shape[1] - 2))

    if a.history_out:
        nse = bars['^NSEI'].index
        H = nse[(nse >= pd.Timestamp('2025-04-01')) & (nse < D.min())]
        hist = build_table(bars, names, H, earnings=earnings).merge(yahoo_labels(bars, names, H), on=['date', 'name'])
        write_csv(hist, a.history_out)
        print('wrote %s: %d earlier NSE days (%s..%s), %d rows, %.1f%% moved'
              % (a.history_out, len(H), H.min().date(), H.max().date(), len(hist), 100 * hist['moved'].mean()))


if __name__ == '__main__':
    main()
