"""
Best mandi to sell at: ranks today's REAL mandi prices near a farmer by what they
would actually take home after transport.

  * Prices: the live data.gov.in / Agmarknet daily feed (same as the Price page).
  * Mandi location: its district's coordinates (datasets/district_coords.csv), with a
    one-off geocoder lookup for district names the table doesn't know, cached in
    datasets/geo_cache.json.
  * Distance: straight line x ROAD_FACTOR, a standard approximation of road distance.
  * Take-home: modal price x quantity - round-trip fuel cost of the farmer's vehicle.
"""
import os
import re
import json
import threading

import numpy as np
import pandas as pd
import requests

from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor

from ml_models.mandi_price_service import fetch_mandi_records, fetch_mandi_day, commodity_name
from ml_models.data_prep.download_mandi_history import CROP_NAMES

RECENT_DAYS = 5      # past days of reports to use besides today's live feed
LOOKBACK_DAYS = 10   # the history dataset can lag a few days, so look a little further back to find them

HERE = os.path.dirname(os.path.abspath(__file__))
COORDS_PATH = os.path.join(HERE, 'datasets', 'district_coords.csv')
GEO_CACHE_PATH = os.path.join(HERE, 'datasets', 'geo_cache.json')
ROAD_FACTOR = 1.3
STATE_ALIASES = {'keralam': 'kerala', 'orissa': 'odisha', 'pondicherry': 'puducherry'}

_lock = threading.Lock()
_coords = None
_geo_cache = None


def _norm(s):
    return re.sub(r'[^a-z]', '', str(s).lower())


def _load():
    global _coords, _geo_cache
    if _coords is None:
        c = pd.read_csv(COORDS_PATH)
        c = c[c['status'] == 'ok']
        _coords = {(_norm(s), _norm(d)): (la, lo) for s, d, la, lo in zip(c['state'], c['district'], c['lat'], c['lon'])}
    if _geo_cache is None:
        _geo_cache = json.load(open(GEO_CACHE_PATH, encoding='utf-8')) if os.path.exists(GEO_CACHE_PATH) else {}


def _geocode_district(state, district):
    """Coordinates for a district the table doesn't know, via Photon (OpenStreetMap). Cached, including misses."""
    key = f'{state}|{district}'
    if key in _geo_cache:
        return _geo_cache[key]
    clean = re.sub(r'\(.*?\)|/.*', ' ', district).strip()
    found = None
    try:
        r = requests.get('https://photon.komoot.io/api/', params={'q': f'{clean}, {state}', 'limit': 5, 'lang': 'en'},
                         headers={'User-Agent': 'AgriSmartAI/1.0'}, timeout=10)
        r.raise_for_status()
        for f in r.json().get('features', []):
            if f['properties'].get('countrycode') == 'IN':
                lon, lat = f['geometry']['coordinates']
                found = [lat, lon]
                break
    except (requests.exceptions.RequestException, ValueError, KeyError):
        return None  # network trouble: don't cache, try again next time
    with _lock:
        _geo_cache[key] = found
        with open(GEO_CACHE_PATH, 'w', encoding='utf-8') as f:
            json.dump(_geo_cache, f, indent=0)
    return found


def _district_location(state, district):
    s = STATE_ALIASES.get(_norm(state), _norm(state))
    hit = _coords.get((s, _norm(district)))
    if hit:
        return hit
    g = _geocode_district(state, district)
    return tuple(g) if g else None


def _road_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(a)) * ROAD_FACTOR)


def _parse_day(s):
    try:
        return pd.to_datetime(s, format='%d/%m/%Y').date()
    except (ValueError, TypeError):
        return None


def _recent_records(crop):
    """Today's live reports plus up to RECENT_DAYS earlier days that have data."""
    live = fetch_mandi_records(commodity_name(crop))
    if isinstance(live, dict):
        return live
    names = CROP_NAMES.get(crop.lower(), [commodity_name(crop)])
    days = [(date.today() - timedelta(days=i)).strftime('%d/%m/%Y') for i in range(1, LOOKBACK_DAYS + 1)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        past = list(ex.map(lambda d: fetch_mandi_day(names, d), days))
    with_data = [p for p in past if p][:RECENT_DAYS]
    return list(live) + [r for day in with_data for r in day]


def warm_geo_cache(crops):
    """Look up every district the feed uses for these crops once, so farmers never wait for it."""
    _load()
    pairs = set()
    for crop in crops:
        recs = _recent_records(crop)
        if isinstance(recs, list):
            pairs |= {(r['state'], r['district']) for r in recs}
    missing = [p for p in pairs if not _coords.get((STATE_ALIASES.get(_norm(p[0]), _norm(p[0])), _norm(p[1])))
               and f'{p[0]}|{p[1]}' not in _geo_cache]
    for state, district in missing:
        _geocode_district(state, district)
    return len(pairs), len(missing)


def best_mandis(crop, lat, lon, quantity_q, fuel_price, mileage_kmpl, max_km=200, top=5):
    """Returns {'rows': [...best first], 'nearest': row, 'date': ..., 'considered': n, ...}
    or {'error': message}. Each mandi's most recent report (today or the last few days) is used."""
    _load()
    records = _recent_records(crop)
    if isinstance(records, dict):
        return records
    if not records:
        return {'error': f'No mandi reported {crop} prices recently.'}

    latest = {}
    for r in records:
        day = _parse_day(r.get('arrival_date'))
        if day is None:
            continue
        key = (r['state'], r['district'], r['market'])
        if key not in latest or day > latest[key]:
            latest[key] = day
    by_market = {}
    for r in records:
        try:
            price = float(r.get('modal_price') or 0)
        except (ValueError, TypeError):
            continue
        key = (r['state'], r['district'], r['market'])
        day = _parse_day(r.get('arrival_date'))
        if price <= 0 or day is None or day != latest.get(key):
            continue
        by_market.setdefault(key, {'prices': [], 'date': r.get('arrival_date', ''), 'day': day})['prices'].append(price)

    rows = []
    for (state, district, market), v in by_market.items():
        loc = _district_location(state, district)
        if not loc:
            continue
        km = _road_km(lat, lon, loc[0], loc[1])
        if km > max_km:
            continue
        price = float(np.median(v['prices']))
        fuel = (2 * km / max(mileage_kmpl, 0.5)) * fuel_price
        gross = price * quantity_q
        rows.append({'market': market.title(), 'district': district, 'state': state, 'km': round(km),
                     'price': round(price), 'fuel_cost': round(fuel), 'gross': round(gross),
                     'net': round(gross - fuel), 'net_per_q': round((gross - fuel) / quantity_q),
                     'varieties': len(v['prices']), 'date': v['date'],
                     'days_old': (date.today() - v['day']).days})
    if not rows:
        return {'error': f'No mandi within about {max_km} km reported {crop} prices in the past week. It may be out of season here, or try a larger distance.'}

    rows.sort(key=lambda r: -r['net'])
    nearest = min(rows, key=lambda r: r['km'])
    for r in rows:
        r['extra_vs_nearest'] = r['net'] - nearest['net']
    best = rows[:top]
    return {'rows': best, 'nearest': nearest, 'nearest_in_list': nearest in best,
            'considered': len(rows), 'max_km': max_km,
            'date': max((r for r in rows), key=lambda r: -r['days_old'])['date'],
            'commodity': commodity_name(crop)}
