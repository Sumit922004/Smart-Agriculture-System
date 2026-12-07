"""
6-month price outlook from real monthly price data (see train_price_forecast.py).

For each covered crop the trained setup is either the model (onion, potato:
seasonal swings it predicts better than "no change") or "no change" (stable,
MSP-anchored crops), with a likely range from recent real forecast errors.

If a live mandi price is supplied (data.gov.in), the outlook is applied to it,
starting from today's price; otherwise it starts from the latest month of the
mandi history. Both are mandi (wholesale) prices in Rs/quintal.
"""
import os

import numpy as np
import pandas as pd

from ml_models.train_price_forecast import MODEL_PATH, META_PATH, series_features, load_prices

_bundle = None
_history = None


def _load():
    global _bundle, _history
    if _bundle is None and os.path.exists(MODEL_PATH):
        import json
        import joblib
        _bundle = joblib.load(MODEL_PATH)
        with open(META_PATH, encoding='utf-8') as f:
            _bundle['meta'] = json.load(f)
        _history = load_prices()
    return _bundle


def covered_crops():
    b = _load()
    return list(b['crops']) if b else []


def price_outlook(crop, anchor_per_quintal=None, anchor_month=None, months_ahead=6):
    """Returns None for crops without real price history, else a dict with real history,
    the outlook for the next `months_ahead` months, and how it was produced.

    anchor_per_quintal / anchor_month: a live mandi price and the month it is from. The
    outlook's changes are measured from the last month of price history, so they are
    re-based to the anchor month -- otherwise a seasonal rise that has already happened
    (and is already in today's price) would be counted twice."""
    b = _load()
    crop = crop.lower()
    if not b or crop not in b['crops']:
        return None
    s = _history[(_history['crop'] == crop) & (_history['region'] == 'All India')].set_index('month')['price'].sort_index()
    f = series_features(np.log(s))
    origin = f.index.max()
    base = f.loc[origin]
    if base[['mom1', 'mom3', 'mom6', 'mom12', 'dev24']].isna().any():
        return None
    latest_q = float(s[origin])  # Rs/quintal

    raw = []  # log change from the last month of history, per future month
    for h in range(1, months_ahead + 1):
        tgt = origin + pd.DateOffset(months=h)
        x = pd.DataFrame([{'crop_code': b['crops'].index(crop), 'h': h, 'origin_month': origin.month,
                           'target_month': tgt.month, 'mom1': base['mom1'], 'mom3': base['mom3'],
                           'mom6': base['mom6'], 'mom12': base['mom12'], 'dev24': base['dev24'],
                           'is_national': 1}])[b['features']]
        c = b['choice'][f'{crop}|{h}']
        raw.append((tgt, c, float(b['model'].predict(x)[0]) if c['method'] == 'model' else 0.0))

    if anchor_per_quintal:
        basis, level = 'mandi', anchor_per_quintal
        ref = pd.Timestamp(anchor_month).to_period('M').to_timestamp() if anchor_month is not None else origin
        base_change = next((chg for tgt, _, chg in raw if tgt == ref), 0.0)
        raw = [r for r in raw if r[0] > ref]
    else:
        basis, level, ref, base_change = 'history', latest_q, origin, 0.0

    rows = []
    for tgt, c, chg in raw:
        rel = chg - base_change
        rows.append({'month': tgt, 'label': tgt.strftime('%b %Y'), 'method': c['method'],
                     'change_pct': round(np.expm1(rel) * 100, 1),
                     'price': round(level * np.exp(rel)),
                     'low': round(level * np.exp(rel + c['lo'])),
                     'high': round(level * np.exp(rel + c['hi']))})
    if not rows:
        return None

    hist = s[s.index > origin - pd.DateOffset(months=12)]
    scale = 1.0  # history and outlook are both mandi prices
    uses_model = any(r['method'] == 'model' for r in rows)
    best = max(rows, key=lambda r: r['price']) if uses_model else None
    worst = min(rows, key=lambda r: r['price']) if uses_model else None
    h3 = b['meta']['per_crop_h3'].get(crop, {})
    return {
        'crop': crop, 'basis': basis, 'latest_month': origin.strftime('%b %Y'),
        'reference_label': 'today\'s mandi price' if basis == 'mandi' else origin.strftime('%b %Y') + ' mandi price',
        'latest_price': round(level), 'latest_history_price': round(latest_q),
        'history_labels': [m.strftime('%b %Y') for m in hist.index],
        'history_values': [round(v * scale) for v in hist.values],
        'outlook': rows, 'uses_model': uses_model,
        'best_month': best['label'] if best and best['change_pct'] > 2 else None,
        'best_change_pct': best['change_pct'] if best else 0.0,
        'fall_month': worst['label'] if worst and worst['change_pct'] < -5 and best['change_pct'] <= 2 else None,
        'fall_change_pct': worst['change_pct'] if worst else 0.0,
        'test_error_pct_3m': h3.get('ours_mae_pct') if b['choice'][f'{crop}|3']['method'] == 'model'
                             else h3.get('no_change_mae_pct'),
        'source': b['meta']['trained_on'],
    }


def outlook_for_month(outlook, month, year):
    """The outlook row for a requested month, or None if it is outside the outlook window."""
    target = pd.Timestamp(year=year, month=month, day=1)
    for r in outlook['outlook']:
        if r['month'] == target:
            return r
    return None
