"""Feature construction shared by training (train.py) and prediction (predict.py).

Everything for target day D is built from info files dated <= D, so it is known before D's open:

* D's own info row: implied vol, its trend and cross-sectional z-score, yesterday's range and
  liquidity.
* A history of each stock's *realised* daily moves. Day X's high and low appear as phi/plo in the
  info file of the next trading day Y, and X's reference close is pclose in X's own file. So for
  consecutive trading days (X, Y):
      up_X = phi_Y / pclose_X - 1,   dn_X = 1 - plo_Y / pclose_X
  which matches train_labels.csv exactly (checked). The pair is used only when no weekday lies
  between X and Y, because the VIX date (vix_asof) can skip trading days that have no VIX file,
  and then phi/plo belong to a different day.
  During training the history can also be filled from train_labels.csv. A label for day X < D
  was public before D's open, so this is not look-ahead.
"""
import glob
import math
import os

import numpy as np
import pandas as pd

SQRT252 = math.sqrt(252.0)
INFO_NUM = ['pclose', 'phi', 'plo', 'pvolume', 'mddv_20', 'vix', 'vix_1m', 'vix_3m', 'vix_6m',
            'vix_1y', 'vix_zscore_smooth', 'vix_zscore_raw']

FEATURES = [
    # implied volatility (from D's info row)
    'log_iv', 'vix_ratio_1m', 'vix_ratio_3m', 'vix_ratio_1y', 'zscore', 'zscore_raw_diff',
    'iv_rel_mkt',
    # yesterday's bar (from D's info row)
    'log_prev_range', 'prev_close_pos', 'log_turnover_ratio',
    # realised history (from earlier days)
    'log_last_move', 'log_ewm_move_3', 'log_ewm_move_10', 'log_mean_move_20', 'frac_moved_10',
    'log_ewm_range_5',
    # combined volatility estimate vs the 2% band
    'log_band_over_sigma',
    # market-wide state on D
    'mkt_log_iv', 'mkt_log_prev_range', 'mkt_log_last_move', 'mkt_frac_last_moved',
    'mkt_vix_ratio_1m',
    # calendar
    'gap_days',
]


def load_info(hist_dir, upto=None):
    """All <date>_n50.info.csv files in hist_dir (optionally only dates <= upto) as one DataFrame."""
    frames = []
    for p in sorted(glob.glob(os.path.join(hist_dir, '*_n50.info.csv'))):
        d = os.path.basename(p)[:8]
        if upto is not None and d > upto:
            continue
        frames.append(pd.read_csv(p, dtype={'date': str, 'name': str, 'vix_asof': str}))
    df = pd.concat(frames, ignore_index=True)
    for c in INFO_NUM:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['date'] = df['date'].astype(str)
    return df


def _weekdays_between(x, y):
    """Number of Mon-Fri days strictly between dates x < y (YYYYMMDD strings)."""
    return int(np.busday_count(pd.Timestamp(x).date() + pd.Timedelta(days=1), pd.Timestamp(y).date()))


def realized_from_info(info):
    """Realised (up, dn) moves of day X derived from consecutive info files, one row per (X, name)."""
    dates = sorted(info['date'].unique())
    pairs = [(x, y) for x, y in zip(dates[:-1], dates[1:]) if _weekdays_between(x, y) == 0]
    if not pairs:
        return pd.DataFrame(columns=['date', 'name', 'up', 'dn'])
    px = info[['date', 'name', 'pclose']]
    nxt = info[['date', 'name', 'phi', 'plo']].rename(columns={'date': 'y'})
    pr = pd.DataFrame(pairs, columns=['date', 'y'])
    m = pr.merge(px, on='date').merge(nxt, on=['y', 'name'])
    m = m.dropna(subset=['pclose', 'phi', 'plo'])
    m = m[m['pclose'] > 0]
    m['up'] = m['phi'] / m['pclose'] - 1.0
    m['dn'] = 1.0 - m['plo'] / m['pclose']
    return m[['date', 'name', 'up', 'dn']].reset_index(drop=True)


def realized_from_labels(labels):
    """Realised moves from a train_labels.csv DataFrame (percent columns), same shape as above."""
    r = labels[['date', 'name']].copy()
    r['date'] = r['date'].astype(str)
    r['up'] = labels['up_move_pct'].astype(float) / 100.0
    r['dn'] = labels['down_move_pct'].astype(float) / 100.0
    return r


def merge_realized(primary, extra):
    """Union of two realised tables; rows of `primary` win on duplicate (date, name)."""
    if extra is None or len(extra) == 0:
        return primary
    both = pd.concat([primary, extra], ignore_index=True)
    return both.drop_duplicates(['date', 'name'], keep='first').reset_index(drop=True)


def _log(x, floor=1e-4):
    return np.log(np.maximum(x, floor))


def _history_features(realized):
    """Per-stock running statistics after each realised day X (state known from X's next open on)."""
    r = realized.sort_values(['name', 'date']).copy()
    r['move'] = np.maximum(r['up'], r['dn']).clip(lower=0.0)
    r['range'] = (r['up'] + r['dn']).clip(lower=0.0)
    r['moved'] = (r['move'] > 0.02).astype(float)
    g = r.groupby('name', group_keys=False)
    r['last_move'] = r['move']
    r['ewm_move_3'] = g['move'].transform(lambda s: s.ewm(halflife=3, min_periods=1).mean())
    r['ewm_move_10'] = g['move'].transform(lambda s: s.ewm(halflife=10, min_periods=1).mean())
    r['mean_move_20'] = g['move'].transform(lambda s: s.rolling(20, min_periods=1).mean())
    r['frac_moved_10'] = g['moved'].transform(lambda s: s.rolling(10, min_periods=1).mean())
    r['ewm_range_5'] = g['range'].transform(lambda s: s.ewm(halflife=5, min_periods=1).mean())
    r['hist_n'] = g.cumcount() + 1
    cols = ['last_move', 'ewm_move_3', 'ewm_move_10', 'mean_move_20', 'frac_moved_10',
            'ewm_range_5', 'hist_n']
    r['hdate'] = pd.to_datetime(r['date'])
    return r[['name', 'hdate'] + cols]


def build_features(info, realized, target_dates=None):
    """Feature table (one row per (date, name) of `info`, restricted to target_dates if given).

    Rows keep NaN where an input is missing; `complete` marks rows whose core inputs (pclose, vix)
    are present, which is always the case in grading."""
    df = info if target_dates is None else info[info['date'].isin(set(target_dates))]
    df = df.copy()
    df['tdate'] = pd.to_datetime(df['date'])
    df['complete'] = df['pclose'].notna() & df['vix'].notna() & (df['vix'] > 0)

    iv = df['vix'] / 100.0 / SQRT252
    df['iv'] = iv
    df['log_iv'] = _log(iv)
    df['vix_ratio_1m'] = df['vix'] / df['vix_1m']
    df['vix_ratio_3m'] = df['vix'] / df['vix_3m']
    df['vix_ratio_1y'] = df['vix'] / df['vix_1y']
    df['zscore'] = df['vix_zscore_smooth']
    df['zscore_raw_diff'] = df['vix_zscore_raw'] - df['vix_zscore_smooth']
    prev_range = (df['phi'] - df['plo']) / df['pclose']
    df['prev_range'] = prev_range
    df['log_prev_range'] = _log(prev_range)
    span = (df['phi'] - df['plo']).where(lambda s: s > 0)
    df['prev_close_pos'] = (df['pclose'] - df['plo']) / span
    df['log_turnover_ratio'] = _log(df['pvolume'] / df['mddv_20'], floor=1e-3)
    asof = pd.to_datetime(df['vix_asof'], errors='coerce')
    df['gap_days'] = (df['tdate'] - asof).dt.days.clip(upper=7)

    # realised history: latest state strictly before D
    df = df.sort_values('tdate')
    if realized is not None and len(realized):
        h = _history_features(realized).sort_values('hdate')
        df = pd.merge_asof(df, h, left_on='tdate', right_on='hdate', by='name',
                           allow_exact_matches=False, direction='backward')
    else:
        for c in ['last_move', 'ewm_move_3', 'ewm_move_10', 'mean_move_20', 'frac_moved_10',
                  'ewm_range_5', 'hist_n']:
            df[c] = np.nan
    df['hist_n'] = df['hist_n'].fillna(0.0)
    df['log_last_move'] = _log(df['last_move'])
    df['log_ewm_move_3'] = _log(df['ewm_move_3'])
    df['log_ewm_move_10'] = _log(df['ewm_move_10'])
    df['log_mean_move_20'] = _log(df['mean_move_20'])
    df['log_ewm_range_5'] = _log(df['ewm_range_5'])

    # combined daily-move scale: implied sd and realised typical move (a max excursion is ~0.8x
    # the implied close-to-close sd on average), falling back to implied alone
    iv = df['iv']
    sig = np.where(df['ewm_move_10'].notna(), np.sqrt(0.5 * iv ** 2 + 0.5 * (df['ewm_move_10'] / 0.8) ** 2), iv)
    df['log_band_over_sigma'] = np.log(0.02) - _log(pd.Series(sig, index=df.index))

    # market-wide state on D (medians over the stocks with data)
    g = df.groupby('date')
    df['mkt_log_iv'] = g['log_iv'].transform('median')
    df['iv_rel_mkt'] = df['log_iv'] - df['mkt_log_iv']
    df['mkt_log_prev_range'] = g['log_prev_range'].transform('median')
    df['mkt_log_last_move'] = g['log_last_move'].transform('median')
    df['mkt_frac_last_moved'] = g['last_move'].transform(lambda s: (s > 0.02).mean() if s.notna().any() else np.nan)
    df['mkt_vix_ratio_1m'] = g['vix_ratio_1m'].transform('median')

    keep = ['date', 'name', 'complete'] + FEATURES
    return df[keep].sort_values(['date', 'name']).reset_index(drop=True)


USER_LOG_KEYS = ('absret', 'rv', 'mm_', 'range', 'lvl', 'xs_')


def load_user(path, upto=None):
    """user_historical_info.csv with the u_ columns transformed for the model (logs of scale-like
    columns, plus log|ret1|). The raw price level u_s_close is dropped (it only serves look-ahead checks)."""
    if not path or not os.path.exists(path):
        return None
    u = pd.read_csv(path, dtype={'date': str, 'name': str})
    if upto is not None:
        u = u[u['date'] <= upto]
    return transform_user(u)


def transform_user(u, keep=()):
    """Model-ready u_ columns (see load_user); columns named in `keep` are passed through."""
    cols = [c for c in u.columns if c.startswith('u_') and c != 'u_s_close']
    out = u[['date', 'name'] + list(keep)].copy()
    for c in cols:
        v = pd.to_numeric(u[c], errors='coerce')
        if any(k in c for k in USER_LOG_KEYS):
            out[c] = _log(v)
        else:
            out[c] = v
            if c.endswith('ret1'):
                out[c + '_abs'] = _log(v.abs())
    return out


def add_user(feat, user):
    if user is None:
        return feat
    return feat.merge(user, on=['date', 'name'], how='left')


def features_for_date(hist_dir, date, user_path=None):
    """What predict.py needs: the feature rows of `date`, using only info files dated <= date
    and user rows dated <= date."""
    info = load_info(hist_dir, upto=date)
    realized = realized_from_info(info)
    feat = build_features(info, realized, target_dates=[date])
    return add_user(feat, load_user(user_path, upto=date))
