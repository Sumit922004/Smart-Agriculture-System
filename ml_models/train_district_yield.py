"""
Trains the yield model on real district-level data (see
ml_models/data_prep/build_district_yield_data.py for how it is built).

Features: crop, season, district latitude/longitude, crop year, season rainfall
(mm) and season mean temperature (C). Target: yield in tonnes/hectare, learned
on a log scale so a 10% error on lentil counts the same as on sugarcane.

Honest evaluation: 5-fold cross-validation grouped by DISTRICT, so every score
is measured on districts the model never saw during training. That is the
situation a farmer in a new location creates.

Run:  python -m ml_models.train_district_yield
"""
import os
import json
import time

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'datasets', 'district_yield_data.csv')
MODELS_DIR = os.path.join(HERE, 'saved_models')
MIN_ROWS_PER_CROP = 400
FEATURES = ['crop_code', 'season_code', 'lat', 'lon', 'year', 'season_rain_mm', 'season_temp_c']

PARAMS = dict(n_estimators=500, max_depth=8, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.9, min_child_weight=3, random_state=42, n_jobs=4)


def encode(df, crops, seasons):
    out = df.copy()
    out['crop_code'] = out['crop'].map({c: i for i, c in enumerate(crops)})
    out['season_code'] = out['season'].map({s: i for i, s in enumerate(seasons)})
    return out


def main():
    df = pd.read_csv(DATA)
    counts = df['crop'].value_counts()
    crops = sorted(counts[counts >= MIN_ROWS_PER_CROP].index)
    dropped = sorted(set(df['crop']) - set(crops))
    df = df[df['crop'].isin(crops)]
    seasons = sorted(df['season'].unique())
    df = encode(df, crops, seasons)
    print(f'Rows: {len(df)}  crops: {len(crops)}  districts: {df["district"].nunique()}  years: {df["year"].min()}-{df["year"].max()}')
    if dropped:
        print(f'Too little real data for: {dropped} (the app keeps using its labelled estimate for these)')

    X, y = df[FEATURES], np.log(df['yield_t_ha'])
    groups = df['state'] + '|' + df['district']

    oof = np.zeros(len(df))
    t0 = time.time()
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
        m = xgb.XGBRegressor(**PARAMS)
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict(X.iloc[te])
        print(f'  fold {fold}/5 done ({time.time() - t0:.0f}s)')

    pred, actual = np.exp(oof), df['yield_t_ha'].values
    ape = np.abs(pred - actual) / actual
    print(f'\nOut-of-district accuracy (all crops): R2 on log-yield = {r2_score(y, oof):.3f}, '
          f'median error = {np.median(ape) * 100:.1f}%')

    # Baseline: what a model with no location/weather knowledge would say
    # (the crop's typical yield) -- the improvement over this is what real
    # location + weather data buys.
    crop_median = df.groupby('crop')['yield_t_ha'].transform('median').values
    base_ape = np.abs(crop_median - actual) / actual
    print(f'Baseline (crop average only):         median error = {np.median(base_ape) * 100:.1f}%\n')

    report = {}
    print(f'{"crop":12s} {"rows":>6s} {"model err":>10s} {"baseline":>9s}')
    for crop in crops:
        mask = (df['crop'] == crop).values
        report[crop] = {'rows': int(mask.sum()),
                        'median_error_pct': round(float(np.median(ape[mask]) * 100), 1),
                        'baseline_error_pct': round(float(np.median(base_ape[mask]) * 100), 1)}
        r = report[crop]
        print(f'{crop:12s} {r["rows"]:6d} {r["median_error_pct"]:9.1f}% {r["baseline_error_pct"]:8.1f}%')

    final = xgb.XGBRegressor(**PARAMS)
    final.fit(X, y)
    joblib.dump({'model': final, 'crops': crops, 'seasons': seasons, 'features': FEATURES,
                 'max_year': int(df['year'].max())}, os.path.join(MODELS_DIR, 'district_yield_model.joblib'))
    meta = {'trained_on': 'Govt. of India district crop statistics + NASA POWER weather',
            'rows': int(len(df)), 'districts': int(df['district'].nunique()),
            'years': [int(df['year'].min()), int(df['year'].max())],
            'overall_median_error_pct': round(float(np.median(ape) * 100), 1),
            'baseline_median_error_pct': round(float(np.median(base_ape) * 100), 1),
            'validation': 'grouped 5-fold by district (unseen districts)',
            'per_crop': report, 'updated': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(os.path.join(MODELS_DIR, 'district_yield_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print('\nSaved district_yield_model.joblib and district_yield_meta.json')


if __name__ == '__main__':
    main()
