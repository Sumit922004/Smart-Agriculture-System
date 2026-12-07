"""
Builds ml_models/datasets/price_history_monthly.csv: real monthly retail prices
(Rs per kg) per crop for each state and for all-India, from the Government of
India's price monitoring (Department of Consumer Affairs), published openly by
WFP / FAO GIEWS on the Humanitarian Data Exchange (licence CC BY-IGO).

Retail prices run above mandi (wholesale) prices, but they move together, so
the price model learns relative changes (seasonality, momentum) from this data.

Run: python -m ml_models.data_prep.build_price_history
"""
import os

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(os.path.dirname(HERE), 'datasets')
RAW = os.path.join(DATASETS, '_raw', 'wfp_food_prices_ind.csv')
URL = ('https://data.humdata.org/dataset/dc663585-4b6f-46ae-a6d6-b2f3e4ea32b5/resource/'
       '3b1ff071-6b01-4998-aa62-2f3efb5d4888/download/wfp_food_prices_ind.csv')
OUT = os.path.join(DATASETS, 'price_history_monthly.csv')

# HDX commodity -> app crop key. Pulses are tracked as split dal at retail.
CROP_MAP = {'Rice': 'rice', 'Wheat': 'wheat', 'Potatoes': 'potato', 'Onions': 'onion',
            'Lentils (masur)': 'lentil', 'Lentils (moong)': 'mungbean', 'Lentils (urad)': 'blackgram'}
FIRST_YEAR = 2010
MIN_MARKETS_PER_MONTH = 3


def main():
    if not os.path.exists(RAW):
        os.makedirs(os.path.dirname(RAW), exist_ok=True)
        r = requests.get(URL, timeout=180)
        r.raise_for_status()
        with open(RAW, 'wb') as f:
            f.write(r.content)
    d = pd.read_csv(RAW, low_memory=False)
    if str(d.iloc[0, 0]).startswith('#'):  # HXL tag row
        d = d.iloc[1:]
    d['date'] = pd.to_datetime(d['date'])
    d['price'] = pd.to_numeric(d['price'], errors='coerce')
    d = d[(d['pricetype'] == 'Retail') & d['commodity'].isin(CROP_MAP) & (d['unit'] == 'KG')
          & (d['date'].dt.year >= FIRST_YEAR) & (d['price'] > 0)].copy()
    d['crop'] = d['commodity'].map(CROP_MAP)
    d['month'] = d['date'].dt.to_period('M').dt.to_timestamp()

    # Drop recording errors: within each crop-month, prices beyond 3x / below 1/3 of the median.
    med = d.groupby(['crop', 'month'])['price'].transform('median')
    before = len(d)
    d = d[(d['price'] <= med * 3) & (d['price'] >= med / 3)]
    print(f'Rows: {len(d)} (dropped {before - len(d)} implausible prices)')

    state = (d.groupby(['crop', 'admin1', 'month'])
             .agg(price=('price', 'median'), markets=('market', 'nunique')).reset_index()
             .rename(columns={'admin1': 'region'}))
    national = (d.groupby(['crop', 'month'])
                .agg(price=('price', 'median'), markets=('market', 'nunique')).reset_index())
    national = national[national['markets'] >= MIN_MARKETS_PER_MONTH]
    national['region'] = 'All India'
    out = pd.concat([national, state], ignore_index=True)[['crop', 'region', 'month', 'price', 'markets']]
    out['price'] = out['price'].round(2)
    out.to_csv(OUT, index=False)

    nat = out[out['region'] == 'All India']
    print(f'Saved {len(out)} monthly prices -> {OUT}')
    print(nat.groupby('crop').agg(months=('month', 'size'), first=('month', 'min'), last=('month', 'max'),
                                  latest_rs_per_kg=('price', 'last')).to_string())
    print(f'Regions: {out["region"].nunique() - 1} states + All India')


if __name__ == '__main__':
    main()
