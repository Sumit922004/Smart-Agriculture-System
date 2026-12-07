"""
Trains the location-based crop suitability model: given a place's real climate
(and FAO EcoCrop fit), how likely is each crop to be established there?
Labels come from real district crop statistics (see
data_prep/build_crop_suitability_data.py).

Honest evaluation: 5-fold cross-validation grouped by district, so every score
is on districts the model never saw. For each held-out district we rank the
30 crops and check how many of the top picks are really established there,
against two baselines:
  * popularity  -- always recommend the crops established in the most districts
  * EcoCrop only -- rank by FAO climate fit alone, no learning

Run: python -m ml_models.train_crop_suitability
"""
import os
import json
import time

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from ml_models.crop_suitability import FEATURES, MODEL_PATH, META_PATH

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'datasets', 'crop_suitability_data.csv')
PARAMS = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.9,
              min_child_weight=2, eval_metric='logloss', random_state=42, n_jobs=4)


def topk_metrics(df, score_col, k):
    """Mean over districts: share of the top-k ranked crops that are established,
    and share of the district's established crops that the top-k caught."""
    prec, rec = [], []
    for _, g in df.groupby('group'):
        top = g.nlargest(k, score_col)
        n_est = g['established'].sum()
        prec.append(top['established'].mean())
        if n_est:
            rec.append(top['established'].sum() / min(n_est, k))
    return float(np.mean(prec)), float(np.mean(rec))


def main():
    df = pd.read_csv(DATA)
    crops = sorted(df['crop'].unique())
    df['group'] = df['state'] + '|' + df['district']
    X, y = df[FEATURES], df['established']
    print(f'Rows: {len(df)}  districts: {df["group"].nunique()}  crops: {len(crops)}  established: {y.mean() * 100:.1f}%')

    df['p_model'] = 0.0
    df['p_popular'] = 0.0
    t0 = time.time()
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, df['group']), 1):
        m = xgb.XGBClassifier(**PARAMS)
        m.fit(X.iloc[tr], y.iloc[tr])
        df.loc[df.index[te], 'p_model'] = m.predict_proba(X.iloc[te])[:, 1]
        popularity = df.iloc[tr].groupby('crop')['established'].mean()
        df.loc[df.index[te], 'p_popular'] = df.iloc[te]['crop'].map(popularity).values
        print(f'  fold {fold}/5 done ({time.time() - t0:.0f}s)')
    df['p_eco'] = df['eco_min'] + 0.01 * (df['eco_temp'] + df['eco_rain'])

    print('\nOn districts the model never saw:')
    print(f'{"method":16s} {"AUC":>6s} {"top-3 correct":>14s} {"top-5 correct":>14s} {"top-5 recall":>13s}')
    results = {}
    for name, col in [('trained model', 'p_model'), ('popularity', 'p_popular'), ('EcoCrop only', 'p_eco')]:
        p3, _ = topk_metrics(df, col, 3)
        p5, r5 = topk_metrics(df, col, 5)
        auc = roc_auc_score(y, df[col])
        results[name] = {'auc': round(auc, 3), 'top3_precision': round(p3, 3), 'top5_precision': round(p5, 3),
                         'top5_recall': round(r5, 3)}
        print(f'{name:16s} {auc:6.3f} {p3 * 100:13.1f}% {p5 * 100:13.1f}% {r5 * 100:12.1f}%')

    per_crop = {}
    for crop, g in df.groupby('crop'):
        if 0 < g['established'].sum() < len(g):
            per_crop[crop] = {'districts_established': int(g['established'].sum()),
                              'auc': round(float(roc_auc_score(g['established'], g['p_model'])), 3)}
    print('\nPer-crop AUC (1.0 = perfect at telling where it is grown):')
    print(', '.join(f'{c} {v["auc"]:.2f}' for c, v in sorted(per_crop.items(), key=lambda kv: -kv[1]['auc'])))

    final = xgb.XGBClassifier(**PARAMS)
    final.fit(X, y)
    imp = dict(zip(FEATURES, map(float, final.feature_importances_)))
    joblib.dump({'model': final, 'crops': crops, 'features': FEATURES}, MODEL_PATH)
    meta = {'trained_on': 'Govt. of India district crop statistics 2005-2015 + NASA POWER climate + FAO EcoCrop',
            'label': 'crop covers >= 1% of the district cropped area',
            'rows': int(len(df)), 'districts': int(df['group'].nunique()), 'crops': crops,
            'validation': 'grouped 5-fold by district (unseen districts)', 'results': results,
            'per_crop': per_crop, 'feature_importance': imp, 'updated': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(META_PATH, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print('\nSaved crop_suitability_model.joblib and crop_suitability_meta.json')


if __name__ == '__main__':
    main()
