"""
Builds the training table for the location-based crop suitability model.

Needs build_district_yield_data.py to have run first (district coords + weather).

Outputs (ml_models/datasets/):
  ecocrop_requirements.csv      FAO EcoCrop ranges for the app's crops
  district_crop_shares.csv      real share (%) of each district's cropped area per crop
  crop_suitability_data.csv     one row per (district, crop): climate + EcoCrop features,
                                label = crop is established there (>= 1% of cropped area)

Run: python -m ml_models.data_prep.build_crop_suitability_data
"""
import os
from calendar import monthrange

import numpy as np
import pandas as pd

from ml_models.data_prep.build_district_yield_data import (
    CROP_MAP, RAW_DIR, COORDS_PATH, WEATHER_PATH, load_raw, log)
from ml_models.crop_suitability import ECOCROP_SPECIES, ECOCROP_PATH, SHARES_PATH, feature_row

DATASETS = os.path.dirname(COORDS_PATH)
ECOCROP_RAW = os.path.join(RAW_DIR, 'ecocrop_db.csv')
ECOCROP_URL = 'https://raw.githubusercontent.com/OpenCLIM/ecocrop/main/EcoCrop_DB.csv'
OUT_PATH = os.path.join(DATASETS, 'crop_suitability_data.csv')

SHARE_MAP = {**CROP_MAP, 'Coconut': 'coconut'}
# Field crops the district statistics record reliably. Fruit crops (mango, grapes,
# orange, papaya...) are badly under-reported there, so "no record" would wrongly
# read as "not grown" -- they are scored by EcoCrop climate fit only, not this model.
LOCATION_MODEL_CROPS = sorted([
    'rice', 'maize', 'wheat', 'barley', 'chickpea', 'pigeonpeas', 'mungbean', 'blackgram', 'lentil',
    'mothbeans', 'groundnut', 'sugarcane', 'cotton', 'jute', 'tobacco', 'banana', 'coconut', 'soybean',
    'potato', 'onion', 'jowar', 'bajra', 'ragi', 'mustard', 'sunflower', 'sesamum', 'turmeric', 'chilli',
    'castor', 'linseed'])
ESTABLISHED_PCT = 1.0
SHARE_YEARS = (2005, 2015)


def build_ecocrop():
    if not os.path.exists(ECOCROP_RAW):
        import requests
        r = requests.get(ECOCROP_URL, timeout=120)
        r.raise_for_status()
        with open(ECOCROP_RAW, 'wb') as f:
            f.write(r.content)
    e = pd.read_csv(ECOCROP_RAW, encoding='latin-1')
    cols = ['TOPMN', 'TOPMX', 'TMIN', 'TMAX', 'ROPMN', 'ROPMX', 'RMIN', 'RMAX',
            'PHOPMN', 'PHOPMX', 'PHMIN', 'PHMAX', 'GMIN', 'GMAX']
    rows = []
    for crop, species in ECOCROP_SPECIES.items():
        match = e[e['ScientificName'] == species]
        if match.empty:
            raise SystemExit(f'EcoCrop record missing for {crop} ({species})')
        rows.append({'crop': crop, 'species': species, **match.iloc[0][cols].to_dict()})
    out = pd.DataFrame(rows)
    out.to_csv(ECOCROP_PATH, index=False)
    log(f'EcoCrop requirements saved for {len(out)} crops')


def build_shares():
    df = load_raw()
    df = df[~df['Crop'].str.contains('total', case=False)]
    df = df[df['Area'] > 0]
    recent = df[df['Crop_Year'].between(*SHARE_YEARS)]
    # Districts with no recent reports fall back to all their years.
    missing = set(map(tuple, df[['State_Name', 'District_Name']].drop_duplicates().values)) - \
        set(map(tuple, recent[['State_Name', 'District_Name']].drop_duplicates().values))
    use = pd.concat([recent, df[df.set_index(['State_Name', 'District_Name']).index.isin(missing)]])

    totals = use.groupby(['State_Name', 'District_Name', 'Crop_Year'])['Area'].sum().rename('total')
    years = totals.reset_index().groupby(['State_Name', 'District_Name'])['Crop_Year'].nunique().rename('n_years')
    mine = use[use['Crop'].isin(SHARE_MAP)].copy()
    mine['crop'] = mine['Crop'].map(SHARE_MAP)
    area = mine.groupby(['State_Name', 'District_Name', 'Crop_Year', 'crop'])['Area'].sum().reset_index()
    area = area.join(totals, on=['State_Name', 'District_Name', 'Crop_Year'])
    area['share'] = area['Area'] / area['total']
    # Average over the district's reporting years; a year without the crop counts as 0.
    summed = area.groupby(['State_Name', 'District_Name', 'crop'])['share'].sum().reset_index()
    summed = summed.join(years, on=['State_Name', 'District_Name'])
    summed['share_pct'] = (summed['share'] / summed['n_years'] * 100).round(3)
    out = summed.rename(columns={'State_Name': 'state', 'District_Name': 'district'})[
        ['state', 'district', 'crop', 'share_pct']]
    out.to_csv(SHARES_PATH, index=False)
    log(f'District crop shares saved: {out["district"].nunique()} districts, {out["crop"].nunique()} crops')
    return out


def monthly_climatology():
    w = pd.read_csv(WEATHER_PATH).dropna(subset=['rain_mm_day', 'temp_c'])
    w = w[w['year'].between(1997, 2015)]
    w['rain_mm'] = [rv * monthrange(int(y), int(m))[1] for rv, y, m in zip(w['rain_mm_day'], w['year'], w['month'])]
    clim = w.groupby(['state', 'district', 'month'])[['rain_mm', 'temp_c']].mean().reset_index()
    out = {}
    for (s, d), g in clim.groupby(['state', 'district']):
        g = g.sort_values('month')
        if len(g) == 12:
            out[(s, d)] = (g['rain_mm'].values, g['temp_c'].values)
    return out


def main():
    build_ecocrop()
    shares = build_shares()
    share_map = {(s, d, c): v for s, d, c, v in shares.itertuples(index=False)}
    coords = pd.read_csv(COORDS_PATH)
    coords = coords[coords['status'] == 'ok']
    clim = monthly_climatology()

    rows = []
    for r in coords.itertuples(index=False):
        if (r.state, r.district) not in clim:
            continue
        rain12, temp12 = clim[(r.state, r.district)]
        for code, crop in enumerate(LOCATION_MODEL_CROPS):
            pct = share_map.get((r.state, r.district, crop), 0.0)
            rows.append({'state': r.state, 'district': r.district, 'crop': crop,
                         **feature_row(crop, code, r.lat, r.lon, rain12, temp12),
                         'share_pct': pct, 'established': int(pct >= ESTABLISHED_PCT)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)
    log(f'\nSaved {len(out)} (district, crop) rows -> {OUT_PATH}')
    log(f'Districts: {out["district"].nunique()}, crops: {out["crop"].nunique()}, '
        f'established pairs: {out["established"].mean() * 100:.1f}%')
    log('Districts where each crop is established:')
    log(', '.join(f'{c} {n}' for c, n in out.groupby('crop')['established'].sum().sort_values(ascending=False).items()))


if __name__ == '__main__':
    main()
