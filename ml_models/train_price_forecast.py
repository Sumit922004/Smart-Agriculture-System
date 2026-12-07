"""
Trains the price outlook model on real monthly MANDI prices (Rs/quintal; see
data_prep/download_mandi_history.py -- data.gov.in / Agmarknet): given a crop's
price history up to this month, predict the % change 1-6 months ahead.

Features: crop, months ahead, calendar month of origin and target (seasonality),
momentum over 1/3/6/12 months, and distance from the 24-month average.

For stable, MSP-anchored crops (rice, wheat, pulses) a learned model often loses
to simply assuming no change, so the method is chosen per crop and horizon on a
VALIDATION period, never on the test period:
  fit on targets <= VAL_TRAIN_END, compare model vs no-change on origins in the
  validation window, keep whichever has lower error.
The chosen setup is then scored once on the TEST period (origins >= TEST_START),
and typical error ranges come from validation residuals.
Baselines reported: no change, and last year's change over the same months.
Run: python -m ml_models.train_price_forecast
"""
import os
import json
import time

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'datasets', 'mandi_history_monthly.csv')
MIN_MARKETS = 3  # a month's median needs at least this many reporting mandis
MODEL_PATH = os.path.join(HERE, 'saved_models', 'price_forecast_model.joblib')
META_PATH = os.path.join(HERE, 'saved_models', 'price_forecast_meta.json')
HORIZONS = range(1, 7)
VAL_TRAIN_END = pd.Timestamp('2022-02-01')  # model used to choose methods learns targets up to here
VAL_START = pd.Timestamp('2022-03-01')      # validation origins (targets stay <= TRAIN_END)
TRAIN_END = pd.Timestamp('2024-02-01')      # last target month the tested model may learn from
TEST_START = pd.Timestamp('2024-03-01')     # first origin month scored
FEATURES = ['crop_code', 'h', 'origin_month', 'target_month', 'mom1', 'mom3', 'mom6', 'mom12', 'dev24', 'is_national']
PARAMS = dict(n_estimators=400, max_depth=5, learning_rate=0.04, subsample=0.8, colsample_bytree=0.9,
              min_child_weight=5, random_state=42, n_jobs=4)


def load_prices():
    """All-India monthly mandi medians (Rs/quintal), one row per crop and month."""
    d = pd.read_csv(DATA, parse_dates=['month']).dropna(subset=['median'])
    d = d.drop_duplicates(['crop', 'month'], keep='last')
    d = d[d['markets'] >= MIN_MARKETS]
    return pd.DataFrame({'crop': d['crop'], 'region': 'All India', 'month': d['month'],
                         'price': d['median'], 'markets': d['markets']}).sort_values(['crop', 'month'])


def series_features(s):
    """s: monthly log-price Series indexed by month (gaps allowed). Returns per-origin features."""
    s = s.asfreq('MS')
    f = pd.DataFrame({'lp': s})
    for k in (1, 3, 6, 12):
        f[f'mom{k}'] = s - s.shift(k)
    f['dev24'] = s - s.rolling(24, min_periods=18).mean()
    return f


def build_samples(df, crops):
    rows = []
    for (crop, region), g in df.groupby(['crop', 'region']):
        s = np.log(g.set_index('month')['price'].sort_index())
        f = series_features(s)
        lp = f['lp']
        for t in f.index:
            base = f.loc[t]
            if base[['lp', 'mom1', 'mom3', 'mom6', 'mom12', 'dev24']].isna().any():
                continue
            for h in HORIZONS:
                tgt = t + pd.DateOffset(months=h)
                if tgt not in lp.index or pd.isna(lp[tgt]):
                    continue
                prev_t, prev_tgt = t - pd.DateOffset(years=1), tgt - pd.DateOffset(years=1)
                last_year = (lp[prev_tgt] - lp[prev_t]) if prev_t in lp.index and prev_tgt in lp.index else np.nan
                rows.append({'crop': crop, 'region': region, 'origin': t, 'target': tgt, 'h': h,
                             'crop_code': crops.index(crop), 'origin_month': t.month, 'target_month': tgt.month,
                             'mom1': base['mom1'], 'mom3': base['mom3'], 'mom6': base['mom6'], 'mom12': base['mom12'],
                             'dev24': base['dev24'], 'is_national': int(region == 'All India'),
                             'y': lp[tgt] - base['lp'], 'last_year': last_year})
    return pd.DataFrame(rows)


def score(d, pred):
    """Mean absolute error in % points, and how often the direction is right when the move is real (>2%)."""
    err = np.abs(np.expm1(pred) - np.expm1(d['y'])) * 100
    big = np.abs(d['y']) > np.log(1.02)
    direction = (np.sign(pred[big]) == np.sign(d['y'][big])).mean() if big.any() else np.nan
    return float(err.mean()), float(direction)


def choose_methods(s, crops, fit_end=VAL_TRAIN_END, val_start=VAL_START, val_end=TRAIN_END):
    """Per crop and horizon: does the model beat no-change on the validation window?
    Also returns the 10th/90th percentile of actual-minus-forecast there, for ranges."""
    fit_part = s[s['target'] <= fit_end]
    val = s[(s['origin'] >= val_start) & (s['target'] <= val_end) & (s['is_national'] == 1)]
    m = xgb.XGBRegressor(**PARAMS).fit(fit_part[FEATURES], fit_part['y'])
    val = val.assign(p_model=m.predict(val[FEATURES]))
    choice = {}
    for crop in crops:
        for h in HORIZONS:
            d = val[(val['crop'] == crop) & (val['h'] == h)]
            if len(d) < 6:
                choice[(crop, h)] = {'method': 'no_change', 'lo': -0.05, 'hi': 0.05}
                continue
            use_model = score(d, d['p_model'].values)[0] < score(d, np.zeros(len(d)))[0]
            pred = d['p_model'].values if use_model else np.zeros(len(d))
            resid = d['y'].values - pred
            choice[(crop, h)] = {'method': 'model' if use_model else 'no_change',
                                 'lo': float(np.percentile(resid, 10)), 'hi': float(np.percentile(resid, 90))}
    return choice


def predict_with_choice(model, choice, d):
    p = model.predict(d[FEATURES])
    use = np.array([choice[(c, h)]['method'] == 'model' for c, h in zip(d['crop'], d['h'])])
    return np.where(use, p, 0.0)


def main():
    df = load_prices()
    crops = sorted(df['crop'].unique())
    s = build_samples(df, crops)
    choice = choose_methods(s, crops)

    train = s[s['target'] <= TRAIN_END]
    test = s[(s['origin'] >= TEST_START) & (s['is_national'] == 1)].dropna(subset=['last_year'])
    print(f'Samples: train {len(train)}, all-India test {len(test)} '
          f'(origins {test["origin"].min():%b %Y} - {test["origin"].max():%b %Y})')
    print('Method chosen on 2022-2024 validation (h1..h6): ' + '; '.join(
        f"{c} {''.join('M' if choice[(c, h)]['method'] == 'model' else '-' for h in HORIZONS)}" for c in crops)
        + '   (M = model, - = no change)')

    model = xgb.XGBRegressor(**PARAMS).fit(train[FEATURES], train['y'])
    test = test.assign(p=predict_with_choice(model, choice, test))

    results = {}
    print('\nAll-India prices, TEST period (never seen, scored once):')
    print(f'{"months ahead":>12s} {"ours":>8s} {"no-change":>10s} {"last-year":>10s}')
    for h in (1, 3, 6):
        d = test[test['h'] == h]
        o_err, _ = score(d, d['p'].values)
        n_err, _ = score(d, np.zeros(len(d)))
        l_err, _ = score(d, d['last_year'].values)
        results[f'h{h}'] = {'ours_mae_pct': round(o_err, 2), 'no_change_mae_pct': round(n_err, 2),
                            'last_year_mae_pct': round(l_err, 2), 'n': int(len(d))}
        print(f'{h:12d} {o_err:7.1f}% {n_err:9.1f}% {l_err:9.1f}%')

    per_crop = {}
    print('\nPer crop, 3 months ahead (ours vs no-change, and direction when the move is >2%):')
    for crop in crops:
        d = test[(test['crop'] == crop) & (test['h'] == 3)]
        o_err, o_dir = score(d, d['p'].values)
        n_err, _ = score(d, np.zeros(len(d)))
        per_crop[crop] = {'method_h3': choice[(crop, 3)]['method'], 'ours_mae_pct': round(o_err, 1),
                          'no_change_mae_pct': round(n_err, 1),
                          'direction': None if choice[(crop, 3)]['method'] == 'no_change' else round(o_dir, 2)}
        print(f"  {crop:10s} {choice[(crop, 3)]['method']:9s} {o_err:5.1f}% vs {n_err:5.1f}%"
              + (f'   direction right {o_dir * 100:3.0f}%' if choice[(crop, 3)]['method'] == 'model' else ''))

    # Deployment: the reported scores above are final. For the live app, re-choose the
    # method per crop with the most recent evidence (the 2024+ window), since market
    # regimes shift -- rice and wheat calmed after the 2022-23 surge.
    deploy_choice = choose_methods(s, crops, fit_end=TRAIN_END, val_start=TEST_START, val_end=s['target'].max())
    print('\nDeployed method per crop (re-chosen on the latest 2024+ data): ' + '; '.join(
        f"{c} {''.join('M' if deploy_choice[(c, h)]['method'] == 'model' else '-' for h in HORIZONS)}" for c in crops))
    final = xgb.XGBRegressor(**PARAMS).fit(s[FEATURES], s['y'])
    joblib.dump({'model': final, 'crops': crops, 'features': FEATURES,
                 'choice': {f'{c}|{h}': v for (c, h), v in deploy_choice.items()}}, MODEL_PATH)
    meta = {'trained_on': 'Real mandi (wholesale) prices, data.gov.in / Agmarknet, all-India monthly median, 2015-'
                          f'{df["month"].max():%Y-%m}',
            'crops': crops, 'regions': int(df['region'].nunique()), 'latest_month': f'{df["month"].max():%Y-%m}',
            'test_period': f'{TEST_START:%Y-%m} onward (not used in training or method choice)', 'results': results,
            'per_crop_h3': per_crop, 'updated': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(META_PATH, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print('\nSaved price_forecast_model.joblib and price_forecast_meta.json')


if __name__ == '__main__':
    main()
