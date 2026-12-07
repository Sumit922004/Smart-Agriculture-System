"""
Builds ml_models/datasets/cultivation_costs.json: the official cost of producing one
quintal of each crop, from the Commission for Agricultural Costs and Prices (CACP),
Ministry of Agriculture, published on data.gov.in (Govt. Open Data Licence).

Cost basis is "A2+FL": everything the farmer pays out (seed, fertilizer, pesticide,
hired labour, machinery, irrigation, ...) plus the value of the family's own labour.
It does NOT include rent for owned land or interest on own capital. It is the cost the
government uses to set MSP (MSP = at least 1.5 x A2+FL).

  national      latest all-India cost and MSP per quintal (kharif 2025-26, rabi 2026-27,
                jute 2025-26)
  state_ratio   how a state's cost per quintal compared with the all-India cost over
                2013-14 to 2017-18 (the only state-wise years published)
  state_cost    onion and potato, which have no all-India figure: the state's 2013-18
                cost per quintal, to be brought up to date with `growth`
  growth        median rise in the all-India cost of the mandated crops from 2017-18 to
                the latest year

Run: python -m ml_models.data_prep.build_cultivation_costs
"""
import json
import os
import sys
from datetime import date

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import Config

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets', 'cultivation_costs.json')
API = 'https://api.data.gov.in/resource/'
HEADERS = {'User-Agent': 'AgriSmartAI/1.0 (+farm advisory app)'}
RESOURCES = {
    'kharif': '4edab3dd-2ec2-4c0d-8121-8944a3d97886',   # KMS 2024-25 and 2025-26, cost + MSP
    'rabi': 'b0a4388f-36e1-4292-90c4-6fe726d36559',     # RMS 2024-25 to 2026-27, cost + MSP
    'jute': '64f07c07-d001-4deb-98d9-5cedb2095cc1',     # 2024-25 to 2026-27, cost + MSP
    'national_old': '35e4ccc8-e949-4b75-8bc5-0cb2dde96fa0',  # all-India 2013-14..2018-19
    'state': 'a24e6a66-32d3-46a0-a5c3-7bcfd58d6e02',    # state-wise 2013-14..2017-18
}

# CACP names (in their several spellings) -> the app's crop keys.
NAMES = {
    'paddy': 'rice', 'paddy (common)': 'rice', 'jowar': 'jowar', 'jowar (hybrid)': 'jowar', 'bajra': 'bajra',
    'ragi': 'ragi', 'maize': 'maize', 'arhar': 'pigeonpeas', 'tur (arhar)': 'pigeonpeas', 'moong': 'mungbean',
    'urad': 'blackgram', 'groundnut': 'groundnut', 'sunflower': 'sunflower', 'sunflower seed': 'sunflower',
    'soyabean': 'soybean', 'soybean$': 'soybean', 'soyabean yellow': 'soybean', 'sesamum': 'sesamum',
    'cotton': 'cotton', 'cotton#': 'cotton', 'cotton (medium staple )': 'cotton', 'cotton (medium staple)': 'cotton',
    'wheat': 'wheat', 'barley': 'barley', 'gram': 'chickpea', 'masur': 'lentil', 'lentil': 'lentil',
    'lentil(masur)': 'lentil', 'r & m': 'mustard', 'rapeseed & mustard': 'mustard', 'rapeseed &mustard': 'mustard',
    'rapeseed and mustard': 'mustard', 'jute': 'jute', 'onion': 'onion', 'potato': 'potato',
}
STATE_NAMES = {'Orissa': 'Odisha'}
OLD_YEARS = ('2013_14', '2016_17', '2017_18')  # years present in both the all-India and state tables


def fetch(resource):
    r = requests.get(API + resource, params={'api-key': Config.DATA_GOV_API_KEY, 'format': 'json', 'limit': 1000},
                     headers=HEADERS, timeout=90)
    r.raise_for_status()
    return r.json()['records']


def num(v):
    try:
        v = float(v)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def crop_key(name):
    return NAMES.get(' '.join(str(name).lower().split()))


def latest(record, label):
    """The most recent season with a published cost, as ('Kharif 2025-26', cost, msp).
    Columns look like 'kms_2025_26___all_india_weighted_cost_of_production'."""
    seasons = sorted({k.split('___')[0] for k in record if k.endswith('___all_india_weighted_cost_of_production')},
                     reverse=True)
    for s in seasons:
        cost = num(record.get(f'{s}___all_india_weighted_cost_of_production'))
        if cost:
            _, y1, y2 = s.split('_')
            return f'{label} {y1}-{y2}', cost, num(record.get(f'{s}___msp'))
    return None


def main():
    if not Config.DATA_GOV_API_KEY:
        raise SystemExit('DATA_GOV_API_KEY is not set in .env')
    national = {}
    for rec in fetch(RESOURCES['kharif']):
        crop = crop_key(rec['commodities'])
        got = latest(rec, 'Kharif')
        if crop and got and crop not in national:
            national[crop] = {'season': got[0], 'cost_q': got[1], 'msp_q': got[2]}
    for rec in fetch(RESOURCES['rabi']):
        crop = crop_key(rec['rabi_crops'])
        got = latest(rec, 'Rabi')
        if crop and got and crop not in national:
            national[crop] = {'season': got[0], 'cost_q': got[1], 'msp_q': got[2]}
    jute = {r['_year']: num(r['jute']) for r in fetch(RESOURCES['jute'])}
    for year in ('2025-26', '2024-25'):
        if jute.get(f'{year} - All India weighted cost of production'):
            national['jute'] = {'season': f'Kharif {year}', 'cost_q': jute[f'{year} - All India weighted cost of production'],
                                'msp_q': jute.get(f'{year} - MSP')}
            break

    old = {}  # crop -> mean all-India cost over OLD_YEARS, and the 2017-18 value
    for rec in fetch(RESOURCES['national_old']):
        crop = crop_key(rec['crop'])
        vals = [num(rec.get(f'_{y}___cost_of_production')) for y in OLD_YEARS]
        if crop and all(vals):
            old[crop] = {'mean': float(np.mean(vals)), '2017_18': vals[-1]}

    growth = [national[c]['cost_q'] / old[c]['2017_18'] for c in national if c in old]
    growth = float(np.median(growth))

    state_ratio, state_cost = {}, {}
    for rec in fetch(RESOURCES['state']):
        crop = crop_key(rec['crop'])
        state = STATE_NAMES.get(rec['state'].strip(), rec['state'].strip())
        vals = [num(v) for k, v in rec.items() if k.startswith('cost_of_production')]
        vals = [v for v in vals if v]
        if not crop or not vals:
            continue
        typical = float(np.median(vals))
        if crop in old:
            state_ratio.setdefault(crop, {})[state] = round(typical / old[crop]['mean'], 3)
        elif crop in ('onion', 'potato'):
            state_cost.setdefault(crop, {})[state] = round(typical, 1)

    data = {
        'built': date.today().isoformat(),
        'basis': 'A2+FL: paid-out costs plus the value of family labour; excludes rent on owned land and interest on own capital',
        'national': national, 'state_ratio': state_ratio, 'state_cost': state_cost,
        'growth': round(growth, 3), 'growth_note': 'median rise in all-India A2+FL cost from 2017-18 to the latest year',
        'sources': {k: f'https://data.gov.in/resource/{v}' for k, v in RESOURCES.items()},
    }
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print(f'Saved {OUT}')
    print(f'  national cost for {len(national)} crops: ' + ', '.join(f"{c} {v['cost_q']:.0f} ({v['season']})" for c, v in sorted(national.items())))
    print(f'  state ratios for {len(state_ratio)} crops; onion/potato states: '
          + ', '.join(f'{c} {len(v)}' for c, v in state_cost.items()) + f'; cost growth since 2017-18 x{growth:.2f}')


if __name__ == '__main__':
    main()
