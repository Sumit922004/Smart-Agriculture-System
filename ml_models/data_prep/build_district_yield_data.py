"""
Builds ml_models/datasets/district_yield_data.csv: real district-level crop
yields (India, 1997-2015) joined with real monthly weather at each district.

Stages (each resumable, so an interrupted run loses nothing):
    python -m ml_models.data_prep.build_district_yield_data coords   [--max-seconds N]
    python -m ml_models.data_prep.build_district_yield_data weather  [--max-seconds N]
    python -m ml_models.data_prep.build_district_yield_data merge

Sources:
  * District-wise season-wise crop production statistics (Area, Production),
    Government of India open data (data.gov.in), via a public GitHub copy.
  * District coordinates: Photon geocoder (OpenStreetMap).
  * Monthly rainfall and temperature: NASA POWER (MERRA-2 / IMERG), free, no key.
"""
import os
import sys
import time
import threading
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(os.path.dirname(HERE), 'datasets')
RAW_DIR = os.path.join(DATASETS, '_raw')
RAW_URL = 'https://raw.githubusercontent.com/jicsjitu/Crop_Production_Analysis/main/crop_production.csv'
RAW_PATH = os.path.join(RAW_DIR, 'district_crop_production.csv')
COORDS_PATH = os.path.join(DATASETS, 'district_coords.csv')
WEATHER_PATH = os.path.join(DATASETS, 'district_weather_monthly.csv')
OUT_PATH = os.path.join(DATASETS, 'district_yield_data.csv')

UA = {'User-Agent': 'AgriSmartAI/1.0 (research project)'}
WEATHER_YEARS = (1997, 2016)  # 2016 needed for rabi seasons that run into the next year

# Dataset crop name -> app crop key
CROP_MAP = {
    'Rice': 'rice', 'Maize': 'maize', 'Wheat': 'wheat', 'Barley': 'barley',
    'Gram': 'chickpea', 'Arhar/Tur': 'pigeonpeas', 'Moong(Green Gram)': 'mungbean',
    'Urad': 'blackgram', 'Masoor': 'lentil', 'Moth': 'mothbeans',
    'Groundnut': 'groundnut', 'Sugarcane': 'sugarcane', 'Cotton(lint)': 'cotton',
    'Jute': 'jute', 'Tobacco': 'tobacco', 'Banana': 'banana', 'Mango': 'mango',
    'Papaya': 'papaya', 'Grapes': 'grapes', 'Orange': 'orange',
    'Soyabean': 'soybean', 'Potato': 'potato', 'Onion': 'onion', 'Jowar': 'jowar',
    'Bajra': 'bajra', 'Ragi': 'ragi', 'Rapeseed &Mustard': 'mustard',
    'Sunflower': 'sunflower', 'Sesamum': 'sesamum', 'Turmeric': 'turmeric',
    'Dry chillies': 'chilli', 'Castor seed': 'castor', 'Linseed': 'linseed',
}
# Cotton and jute production is recorded in bales (170 kg and 180 kg).
BALE_TONNES = {'Cotton(lint)': 0.17, 'Jute': 0.18}

# Months of the crop year that count toward each season's weather.
SEASON_MONTHS = {
    'Kharif': [(0, m) for m in range(6, 11)],
    'Rabi': [(0, 11), (0, 12), (1, 1), (1, 2), (1, 3)],
    'Summer': [(0, m) for m in range(3, 7)],
    'Autumn': [(0, m) for m in range(8, 12)],
    'Winter': [(0, 12), (1, 1), (1, 2), (1, 3)],
    'Whole Year': [(0, m) for m in range(1, 13)],
}

STATE_SYNONYMS = {
    'andhra pradesh': {'andhra pradesh', 'telangana'},
    'odisha': {'odisha', 'orissa'},
    'uttarakhand': {'uttarakhand', 'uttaranchal'},
    'puducherry': {'puducherry', 'pondicherry'},
    'jammu and kashmir': {'jammu and kashmir', 'ladakh'},
    'chhattisgarh': {'chhattisgarh', 'chattisgarh'},
    'dadra and nagar haveli': {'dadra and nagar haveli', 'dadra and nagar haveli and daman and diu'},
}


def log(msg):
    print(msg, flush=True)


def load_raw():
    if not os.path.exists(RAW_PATH):
        os.makedirs(RAW_DIR, exist_ok=True)
        log('Downloading district crop production data...')
        r = requests.get(RAW_URL, headers=UA, timeout=120)
        r.raise_for_status()
        with open(RAW_PATH, 'wb') as f:
            f.write(r.content)
    df = pd.read_csv(RAW_PATH)
    for col in ('State_Name', 'District_Name', 'Crop', 'Season'):
        df[col] = df[col].astype(str).str.strip()
    df['State_Name'] = df['State_Name'].str.title().str.replace(' And ', ' and ')
    df['District_Name'] = df['District_Name'].str.upper()
    return df


def district_list(df):
    return (df[['State_Name', 'District_Name']].drop_duplicates()
            .sort_values(['State_Name', 'District_Name']).itertuples(index=False, name=None))


def state_ok(found, wanted):
    f, w = (found or '').strip().lower(), wanted.strip().lower()
    return f == w or f in STATE_SYNONYMS.get(w, set()) or w in f


# ---------------------------------------------------------------- stage 1
def geocode(state, district):
    q = f'{district.title()}, {state}'
    r = requests.get('https://photon.komoot.io/api/',
                     params={'q': q, 'limit': 8, 'bbox': '68,6,98,36', 'lang': 'en'},
                     headers=UA, timeout=20)
    r.raise_for_status()
    good = [f for f in r.json().get('features', [])
            if f['properties'].get('countrycode') == 'IN' and state_ok(f['properties'].get('state'), state)]
    if not good:
        return None
    for want in ('county', 'district', 'city', 'town'):
        for f in good:
            if f['properties'].get('type') == want:
                lon, lat = f['geometry']['coordinates']
                return lat, lon, f['properties'].get('name', '')
    lon, lat = good[0]['geometry']['coordinates']
    return lat, lon, good[0]['properties'].get('name', '')


def stage_coords(max_seconds):
    df = load_raw()
    done = pd.read_csv(COORDS_PATH) if os.path.exists(COORDS_PATH) else pd.DataFrame(
        columns=['state', 'district', 'lat', 'lon', 'matched', 'status'])
    seen = set(zip(done['state'], done['district']))
    todo = [d for d in district_list(df) if d not in seen]
    log(f'Districts total: {len(seen) + len(todo)}, already done: {len(seen)}, to do: {len(todo)}')
    started, rows, lock = time.time(), [], threading.Lock()

    def work(item):
        if time.time() - started > max_seconds:
            return
        state, district = item
        try:
            res = geocode(state, district)
        except requests.exceptions.RequestException as e:
            return log(f'  network error for {district}: {e}')
        time.sleep(0.5)
        row = ({'state': state, 'district': district, 'lat': res[0], 'lon': res[1], 'matched': res[2], 'status': 'ok'}
               if res else {'state': state, 'district': district, 'lat': np.nan, 'lon': np.nan, 'matched': '', 'status': 'nomatch'})
        with lock:
            rows.append(row)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(work, todo))
    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(COORDS_PATH, index=False)
    ok = int((out['status'] == 'ok').sum())
    log(f'Saved {len(out)} districts ({ok} located, {len(out) - ok} not matched). Remaining: {len(todo) - len(rows)}')


# ---------------------------------------------------------------- stage 2
def fetch_weather(lat, lon):
    params = {'parameters': 'PRECTOTCORR,T2M', 'community': 'AG', 'longitude': round(lon, 3),
              'latitude': round(lat, 3), 'start': WEATHER_YEARS[0], 'end': WEATHER_YEARS[1], 'format': 'JSON'}
    for attempt in range(4):
        r = requests.get('https://power.larc.nasa.gov/api/temporal/monthly/point', params=params, headers=UA, timeout=60)
        if r.status_code == 200:
            p = r.json()['properties']['parameter']
            return p['PRECTOTCORR'], p['T2M']
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()


def stage_weather(max_seconds):
    coords = pd.read_csv(COORDS_PATH)
    coords = coords[coords['status'] == 'ok']
    have = pd.read_csv(WEATHER_PATH) if os.path.exists(WEATHER_PATH) else pd.DataFrame(
        columns=['state', 'district', 'year', 'month', 'rain_mm_day', 'temp_c'])
    done = set(zip(have['state'], have['district']))
    todo = [r for r in coords.itertuples(index=False) if (r.state, r.district) not in done]
    log(f'Located districts: {len(coords)}, weather done: {len(done)}, to do: {len(todo)}')
    started, rows, lock = time.time(), [], threading.Lock()
    fetched = []

    def work(r):
        if time.time() - started > max_seconds:
            return
        try:
            rain, temp = fetch_weather(r.lat, r.lon)
        except Exception as e:
            return log(f'  weather failed for {r.district}: {e}')
        recs = []
        for key, rv in rain.items():
            year, month = int(key[:4]), int(key[4:])
            if month == 13:
                continue
            tv = temp.get(key)
            recs.append({'state': r.state, 'district': r.district, 'year': year, 'month': month,
                         'rain_mm_day': np.nan if rv == -999 else rv, 'temp_c': np.nan if tv in (None, -999) else tv})
        with lock:
            rows.extend(recs)
            fetched.append(r.district)

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(work, todo))
    out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(WEATHER_PATH, index=False)
    log(f'Weather saved for {len(done) + len(fetched)} districts. Remaining: {len(todo) - len(fetched)}')


# ---------------------------------------------------------------- stage 3
def stage_merge():
    df = load_raw()
    df = df[df['Crop'].isin(CROP_MAP)].copy()
    df = df.dropna(subset=['Production'])
    df = df[(df['Area'] > 0) & (df['Production'] > 0)]
    df['tonnes'] = df['Production'] * df['Crop'].map(BALE_TONNES).fillna(1.0)
    df['yield_t_ha'] = df['tonnes'] / df['Area']
    log(f'Rows for modelled crops: {len(df)}')

    # Remove recording errors (e.g. sugarcane at 88,000 t/ha): per crop, anything
    # outside 2.5 interquartile ranges of the log-yield distribution.
    kept = []
    for crop, g in df.groupby('Crop'):
        ly = np.log(g['yield_t_ha'])
        q1, q3 = ly.quantile(.25), ly.quantile(.75)
        iqr = q3 - q1
        mask = (ly >= q1 - 2.5 * iqr) & (ly <= q3 + 2.5 * iqr)
        kept.append(g[mask])
        log(f'  {crop:20s} kept {int(mask.sum()):6d} of {len(g):6d}  median {g["yield_t_ha"].median():.2f} t/ha')
    df = pd.concat(kept)

    coords = pd.read_csv(COORDS_PATH)
    coords = coords[coords['status'] == 'ok'][['state', 'district', 'lat', 'lon']]
    weather = pd.read_csv(WEATHER_PATH)
    weather = weather.dropna(subset=['rain_mm_day', 'temp_c'])
    wmap = {(s, d, y, m): (rn, t) for s, d, y, m, rn, t in
            weather[['state', 'district', 'year', 'month', 'rain_mm_day', 'temp_c']].itertuples(index=False)}

    df = df.merge(coords, left_on=['State_Name', 'District_Name'], right_on=['state', 'district'], how='inner')
    log(f'Rows with a located district: {len(df)}')

    out = []
    for r in df.itertuples(index=False):
        months = SEASON_MONTHS.get(r.Season)
        if not months:
            continue
        rain_total, temps = 0.0, []
        for offset, month in months:
            w = wmap.get((r.State_Name, r.District_Name, r.Crop_Year + offset, month))
            if w is None:
                break
            rain_total += w[0] * monthrange(r.Crop_Year + offset, month)[1]
            temps.append(w[1])
        else:
            out.append((r.State_Name, r.District_Name, round(r.lat, 4), round(r.lon, 4), CROP_MAP[r.Crop], r.Season,
                        r.Crop_Year, round(rain_total, 1), round(float(np.mean(temps)), 2), round(r.yield_t_ha, 4)))
    final = pd.DataFrame(out, columns=['state', 'district', 'lat', 'lon', 'crop', 'season', 'year',
                                       'season_rain_mm', 'season_temp_c', 'yield_t_ha'])
    final.to_csv(OUT_PATH, index=False)
    log(f'\nSaved {len(final)} rows -> {OUT_PATH}')
    log(f'Crops: {final["crop"].nunique()}, districts: {final["district"].nunique()}, years: {final["year"].min()}-{final["year"].max()}')


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    budget = 540
    if '--max-seconds' in sys.argv:
        budget = int(sys.argv[sys.argv.index('--max-seconds') + 1])
    if stage in ('coords', 'all'):
        stage_coords(budget)
    if stage in ('weather', 'all'):
        stage_weather(budget)
    if stage in ('merge', 'all'):
        stage_merge()
