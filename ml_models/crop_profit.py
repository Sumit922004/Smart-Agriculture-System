"""
"Which crop earns most here?" -- expected profit per acre for the crops that farmers in
the nearest district really grow in a season, from real data only:

  yield   the district yield model (real 1997-2015 district yields + real weather), run on
          this location's typical weather for the season; the district's own recorded
          yield where the model doesn't cover the crop
  price   what the crop really sold for in Indian mandis at harvest time in the last two
          harvests (data.gov.in / Agmarknet monthly medians, mandi_history_monthly.csv)
  cost    the official CACP cost of production per quintal (A2+FL: everything paid out plus
          family labour) for the latest season, adjusted for the state, times the state's
          normal yield -- the state cost per quintal is high where state yields are low, so
          the two belong together (build_cultivation_costs.py)

Crops come from the nearest district's records for the season, plus crops recorded in
other districts within 100 km (labelled as such).

Profit = expected yield x harvest price - cost. Ranges come from the yield model's tested
error and the spread of harvest prices. Crops without an official cost are listed with
their income only, never with an invented cost.
"""
import json
import os

import numpy as np
import pandas as pd

from ml_models.yield_prediction import _predict_district

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(HERE, 'datasets')
HA_PER_ACRE = 0.4047
DISTRICT_RADIUS_KM = 100
RECORD_YEARS = (2005, 2015)   # "what farmers here grow now": the last decade of district records
MIN_YEARS_GROWN = 3
HARVESTS = 2                   # prices from the last two harvests (including one under way)
STATE_RATIO_LIMITS = (0.5, 2.5)
MIN_STATE_RECORDS = 10
VOLATILE_SWING = 1.6           # highest harvest price / lowest above this = "price swings a lot"
# Orchards and crops that hold the land for a year or more can't be compared season by
# season (and their old district records include unit errors), so they are left out.
PERENNIAL = {'sugarcane', 'banana', 'papaya', 'mango', 'grapes', 'orange', 'coconut', 'apple', 'pomegranate'}
# District records sometimes file a crop under the season it is harvested or sold in
# (cotton under Rabi, barley under Kharif). These are sown in one season only.
SOWN_ONLY_IN = {
    'Rabi': {'wheat', 'barley', 'chickpea', 'lentil', 'mustard', 'linseed'},
    'Kharif': {'soybean', 'cotton', 'pigeonpeas'},
}

# Yield records are in the units of the production statistics; mandi prices and CACP costs
# are per quintal of what is sold. Paddy is sold, rice is recorded (milled rice is about
# 2/3 of paddy, the government's own conversion); cotton is recorded as lint, sold as
# kapas (seed cotton), of which lint is about a third (ginning out-turn).
SOLD_AS = {'rice': ('paddy', 1 / 0.67), 'cotton': ('kapas (seed cotton)', 1 / 0.34)}

# Months in which a season's crop reaches the mandi.
HARVEST_MONTHS = {'Kharif': (10, 11, 12), 'Rabi': (3, 4, 5), 'Summer': (6, 7), 'Whole Year': tuple(range(1, 13)),
                  'Autumn': (11, 12, 1), 'Winter': (3, 4)}
CROP_LABELS = {
    'rice': 'Paddy (rice)', 'wheat': 'Wheat', 'maize': 'Maize', 'jowar': 'Jowar (sorghum)', 'bajra': 'Bajra (pearl millet)',
    'ragi': 'Ragi (finger millet)', 'barley': 'Barley', 'chickpea': 'Chana / gram (chickpea)',
    'pigeonpeas': 'Tur / arhar (pigeon pea)', 'mungbean': 'Moong (green gram)', 'blackgram': 'Urad (black gram)',
    'lentil': 'Masoor (lentil)', 'mothbeans': 'Moth bean', 'groundnut': 'Groundnut', 'soybean': 'Soybean',
    'mustard': 'Mustard', 'sunflower': 'Sunflower', 'sesamum': 'Til (sesame)', 'castor': 'Castor', 'linseed': 'Linseed',
    'cotton': 'Cotton', 'jute': 'Jute', 'onion': 'Onion', 'potato': 'Potato', 'chilli': 'Chilli (dry)',
    'turmeric': 'Turmeric', 'tobacco': 'Tobacco',
}


def label(crop):
    return CROP_LABELS.get(crop, crop.capitalize())


# Seasonal crops that several states record under "Whole Year"; those records count for
# any season. (Crops that really take the whole year, like sugarcane, do not.)
ANY_SEASON = {'onion', 'potato', 'chilli'}

_cache = {}


def _load():
    if not _cache:
        records = pd.read_csv(os.path.join(DATASETS, 'district_yield_data.csv'))
        _cache['records'] = records[(records['year'] >= RECORD_YEARS[0]) & (records['year'] <= RECORD_YEARS[1])]
        prices = pd.read_csv(os.path.join(DATASETS, 'mandi_history_monthly.csv'), parse_dates=['month'])
        _cache['prices'] = prices.dropna(subset=['median']).drop_duplicates(['crop', 'month'], keep='last')
        with open(os.path.join(DATASETS, 'cultivation_costs.json'), encoding='utf-8') as f:
            _cache['costs'] = json.load(f)
    return _cache


def seasons_here(lat, lon):
    """Seasons with crop records in the nearest district, most common first."""
    district = _nearest_district(lat, lon)
    if district is None:
        return []
    g = district['records']
    return list(g.groupby('season')['crop'].nunique().sort_values(ascending=False).index)


def default_season(month):
    """The season a farmer would be planning in this month."""
    return 'Rabi' if month in (9, 10, 11, 12, 1) else 'Kharif'


def _districts_near(lat, lon):
    """Districts within DISTRICT_RADIUS_KM, nearest first, as a DataFrame with 'km'."""
    r = _load()['records']
    places = r[['state', 'district', 'lat', 'lon']].drop_duplicates(['state', 'district']).copy()
    places['km'] = np.hypot(places['lat'] - lat, (places['lon'] - lon) * np.cos(np.radians(lat))) * 111
    return places[places['km'] <= DISTRICT_RADIUS_KM].sort_values('km')


def _nearest_district(lat, lon):
    near = _districts_near(lat, lon)
    if near.empty:
        return None
    best = near.iloc[0]
    r = _load()['records']
    return {'state': best['state'], 'district': best['district'], 'km': round(float(best['km'])),
            'records': r[(r['state'] == best['state']) & (r['district'] == best['district'])]}


def _candidates(lat, lon, season):
    """{crop: (records, district, km, record season)} for crops grown in this season in the
    nearest district, or failing that in the closest district within range that grows it."""
    r = _load()['records']
    found = {}
    for _, d in _districts_near(lat, lon).iterrows():
        here = r[(r['state'] == d['state']) & (r['district'] == d['district'])]
        for crop, g in here.groupby('crop'):
            if crop in found:
                continue
            for s in (season, 'Whole Year') if crop in ANY_SEASON else (season,):
                rec = g[g['season'] == s]
                if rec['year'].nunique() >= MIN_YEARS_GROWN:
                    found[crop] = (rec, d['district'].title(), round(float(d['km'])), s)
                    break
    return found


def _normal_yield(crop, record_season, state=None):
    """Median recorded yield (t/ha) for the crop and season, in the state or all-India;
    None if the state has fewer than MIN_STATE_RECORDS records."""
    r = _load()['records']
    g = r[(r['crop'] == crop) & (r['season'] == record_season)]
    if state is not None:
        g = g[g['state'] == state]
    return float(g['yield_t_ha'].median()) if len(g) >= MIN_STATE_RECORDS else None


def _harvest_price(crop, season):
    """Median mandi price in the harvest months of the last two harvests, with the lowest
    and highest monthly price among them. Falls back to the last 12 months for crops whose
    harvest months had too few reports."""
    p = _load()['prices']
    p = p[(p['crop'] == crop) & (p['markets'] >= 3)]
    if p.empty:
        return None
    months = HARVEST_MONTHS.get(season, HARVEST_MONTHS['Whole Year'])
    harvest = p[p['month'].dt.month.isin(months)].copy()
    # A harvest that runs over the new year (Nov-Jan) belongs to the year it started in.
    harvest['harvest'] = harvest['month'].dt.year - (harvest['month'].dt.month < months[0]).astype(int)
    keep = sorted(harvest['harvest'].unique())[-HARVESTS:]
    harvest = harvest[harvest['harvest'].isin(keep)]
    basis = 'harvest'
    if len(harvest) < 2 or season == 'Whole Year':
        harvest = p[p['month'] > p['month'].max() - pd.DateOffset(months=12)]
        basis = 'last 12 months'
    if len(harvest) < 2:
        return None
    low, high = float(harvest['median'].min()), float(harvest['median'].max())
    return {'price': float(harvest['median'].median()), 'low': low, 'high': high, 'basis': basis,
            'from': harvest['month'].min().strftime('%b %Y'), 'to': harvest['month'].max().strftime('%b %Y'),
            'months': len(harvest), 'markets': int(harvest['markets'].median()),
            'volatile': high / low > VOLATILE_SWING}


def _cost_per_hectare(crop, state, record_season, factor):
    """(Rs per hectare, Rs per quintal, how it was worked out) from the current official CACP
    figures, or None. A state's cost per quintal is only paired with that state's own normal
    yield; without state yields, the all-India cost is paired with the all-India yield."""
    c = _load()['costs']
    nat = c['national'].get(crop)
    if not nat:
        return None
    state_q = _normal_yield(crop, record_season, state)
    india_q = _normal_yield(crop, record_season)
    ratio = c['state_ratio'].get(crop, {}).get(state)
    if ratio and state_q:
        ratio = float(np.clip(ratio, *STATE_RATIO_LIMITS))
        per_q, normal = nat['cost_q'] * ratio, state_q * 10 * factor
        return (per_q * normal, per_q, f"CACP {nat['season']} all-India ₹{nat['cost_q']:,.0f}/q × {ratio:.2f} "
                f"for {state}, × {state}'s normal yield {normal:.0f} q/ha")
    if india_q:
        normal = india_q * 10 * factor
        return (nat['cost_q'] * normal, nat['cost_q'], f"CACP {nat['season']} all-India ₹{nat['cost_q']:,.0f}/q "
                f"× all-India normal yield {normal:.0f} q/ha (no {state} figures)")
    return None


def _old_official_cost(crop, state):
    """Onion and potato: the only official cost is state-wise for 2013-18. Their costs (mostly
    labour) have risen much faster than the grain costs that could update it, so it is shown
    for reference only and never used to rank profit. (Rs/q, where, years) or None."""
    old = _load()['costs']['state_cost'].get(crop)
    if not old:
        return None
    if old.get(state):
        return old[state], state, '2013-18'
    return float(np.median(list(old.values()))), 'median of states', '2013-18'


def compare(lat, lon, season, acres=1.0, weather=None):
    """Crops ranked by expected profit per acre. `weather` is typical_season_weather() for
    the location and season (rain_mm, temp_c); without it the district's recorded yields
    are used. Returns {'error': ...} when there is no district data nearby."""
    district = _nearest_district(lat, lon)
    if district is None:
        return {'error': f'No district crop records within {DISTRICT_RADIUS_KM} km of this location.'}
    candidates = _candidates(lat, lon, season)
    if not candidates:
        return {'error': f"No crops recorded within {DISTRICT_RADIUS_KM} km for the {season} season."}
    costs = _load()['costs']
    state = district['state']

    rows, skipped, odd = [], [], []
    perennial = sorted(c for c in candidates if c in PERENNIAL)
    wrong_season = {c for s, crops in SOWN_ONLY_IN.items() if s != season for c in crops}
    for crop in sorted(c for c in candidates if c not in PERENNIAL and c not in wrong_season):
        recs, grown_in, grown_km, record_season = candidates[crop]
        rec = recs['yield_t_ha']
        sold_as, factor = SOLD_AS.get(crop, (None, 1.0))
        india = _normal_yield(crop, record_season)
        if india and not india / 6 <= float(rec.median()) <= india * 6:
            odd.append(crop)  # local records far outside the national range: likely a unit error
            continue

        model = (_predict_district(crop, record_season, lat, lon, weather['rain_mm'], weather['temp_c'])
                 if weather and record_season == season else None)
        if model:
            per_ha, err = model
            y_q, y_lo, y_hi = per_ha * 10 * factor, per_ha * 10 * factor * (1 - err), per_ha * 10 * factor * (1 + err)
            yield_source = f'model, typical error ±{round(err * 100)}%'
        else:
            y_q, y_lo, y_hi = (float(rec.median()) * 10 * factor, float(rec.quantile(.25)) * 10 * factor,
                               float(rec.quantile(.75)) * 10 * factor)
            yield_source = f"{grown_in} records {int(recs['year'].min())}-{int(recs['year'].max())}"

        price = _harvest_price(crop, season)
        if not price:
            skipped.append(crop)
            continue
        cost = _cost_per_hectare(crop, state, record_season, factor)
        cost_ha = cost[0] if cost else None
        income = y_q * price['price']
        row = {
            'crop': crop, 'label': label(crop), 'sold_as': sold_as, 'years_grown': int(recs['year'].nunique()),
            'grown_in': grown_in, 'grown_km': grown_km, 'nearby': grown_in.upper() != district['district'].upper(),
            'record_season': record_season,
            'yield_q_acre': y_q * HA_PER_ACRE, 'yield_low': y_lo * HA_PER_ACRE, 'yield_high': y_hi * HA_PER_ACRE,
            'yield_source': yield_source, 'price': price,
            'income_acre': income * HA_PER_ACRE,
            'cost_acre': cost_ha * HA_PER_ACRE if cost else None, 'cost_q': cost[1] if cost else None,
            'cost_note': cost[2] if cost else None, 'old_cost': None if cost else _old_official_cost(crop, state),
            'msp': (costs['national'].get(crop) or {}).get('msp_q'),
        }
        if cost:
            row['profit_acre'] = (income - cost_ha) * HA_PER_ACRE
            row['profit_low'] = (y_lo * price['low'] - cost_ha) * HA_PER_ACRE
            row['profit_high'] = (y_hi * price['high'] - cost_ha) * HA_PER_ACRE
            row['profit_total'] = row['profit_acre'] * acres
        rows.append(row)

    ranked = sorted([r for r in rows if r.get('profit_acre') is not None], key=lambda r: -r['profit_acre'])
    income_only = sorted([r for r in rows if r.get('profit_acre') is None], key=lambda r: -r['income_acre'])
    # The top crop only "clearly" earns most if even its bad-season profit beats the
    # runner-up's typical profit; otherwise the two are too close to call.
    if len(ranked) >= 2:
        ranked[0]['clear_winner'] = ranked[0]['profit_low'] > ranked[1]['profit_acre']
    # The crop that still makes the most in a bad season (low yield and low price).
    safest = max(ranked, key=lambda r: r['profit_low']) if ranked else None
    return {
        'district': district['district'].title(), 'state': district['state'], 'km': district['km'],
        'season': season, 'acres': acres, 'weather': weather, 'ranked': ranked, 'income_only': income_only,
        'safest': safest['label'] if safest and safest['profit_low'] > 0 else None,
        'no_price': [label(c) for c in skipped], 'perennial': [label(c) for c in perennial],
        'odd_records': [label(c) for c in odd],
        'cost_basis': costs['basis'], 'cost_sources': costs['sources'],
    }
