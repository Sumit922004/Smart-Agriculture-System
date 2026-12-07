"""
Typical growing-season weather for a location, from NASA POWER monthly records
(the same source the district yield model was trained on, using the same season
month definitions, so inference inputs match what the model learned from).
"""
import time
from calendar import monthrange

import numpy as np
import requests

from ml_models.data_prep.build_district_yield_data import SEASON_MONTHS

FIRST_YEAR, LAST_YEAR = 2013, 2023  # 10 complete crop years, even for seasons that run into the next year
_CACHE = {}
_TTL = 24 * 3600


def _monthly_records(lat, lon):
    """NASA POWER monthly rain (mm/day), temperature and humidity keyed 'YYYYMM'. Cached."""
    key = (round(lat, 2), round(lon, 2))
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    r = requests.get('https://power.larc.nasa.gov/api/temporal/monthly/point', params={
        'parameters': 'PRECTOTCORR,T2M,RH2M', 'community': 'AG', 'longitude': round(lon, 3),
        'latitude': round(lat, 3), 'start': FIRST_YEAR, 'end': LAST_YEAR + 1, 'format': 'JSON'},
        headers={'User-Agent': 'AgriSmartAI/1.0'}, timeout=45)
    r.raise_for_status()
    body = r.json()
    p = body['properties']['parameter']
    data = (p['PRECTOTCORR'], p['T2M'], p['RH2M'])
    _CACHE[key] = (time.time(), data)
    _GRID_ELEVATION[key] = body['geometry']['coordinates'][2]
    return data


_GRID_ELEVATION = {}
_POINT_ELEVATION = {}
LAPSE_RATE_C_PER_M = 0.0065


def elevation_offset_c(lat, lon):
    """NASA POWER cells are ~50 km wide, so in hills their average elevation is far below
    the actual farm (Shimla: grid 898 m vs 1940 m). Returns the standard lapse-rate
    correction to add to grid temperatures, or 0 if the elevation lookup fails."""
    key = (round(lat, 2), round(lon, 2))
    _monthly_records(lat, lon)
    if key not in _POINT_ELEVATION:
        try:
            r = requests.get('https://api.open-meteo.com/v1/elevation',
                             params={'latitude': lat, 'longitude': lon}, timeout=10)
            r.raise_for_status()
            _POINT_ELEVATION[key] = float(r.json()['elevation'][0])
        except (requests.exceptions.RequestException, KeyError, ValueError, IndexError):
            return 0.0
    grid = _GRID_ELEVATION.get(key)
    return 0.0 if grid is None else (grid - _POINT_ELEVATION[key]) * LAPSE_RATE_C_PER_M


def monthly_climatology(lat, lon, correct_elevation=False):
    """Typical year at a location: (rain mm per calendar month, temp C, humidity %),
    each a 12-item list (Jan..Dec), averaged over FIRST_YEAR..LAST_YEAR. With
    correct_elevation, temperatures are adjusted to the point's true elevation; the
    trained models must NOT use that, since they learned from uncorrected grid values."""
    rain, temp, hum = _monthly_records(lat, lon)
    offset = elevation_offset_c(lat, lon) if correct_elevation else 0.0
    rain12, temp12, hum12 = [], [], []
    for month in range(1, 13):
        rs, ts, hs = [], [], []
        for year in range(FIRST_YEAR, LAST_YEAR + 1):
            k = f'{year}{month:02d}'
            rv, tv, hv = rain.get(k), temp.get(k), hum.get(k)
            if None in (rv, tv, hv) or -999 in (rv, tv, hv):
                continue
            rs.append(rv * monthrange(year, month)[1])
            ts.append(tv)
            hs.append(hv)
        if not rs:
            raise ValueError('Incomplete weather records for this location')
        rain12.append(float(np.mean(rs)))
        temp12.append(float(np.mean(ts)) + offset)
        hum12.append(float(np.mean(hs)))
    return rain12, temp12, hum12


def typical_season_weather(lat, lon, season):
    """Average season rainfall (mm) and mean temperature (C) over recent years.
    Raises ValueError for an unknown season, requests exceptions on network failure."""
    months = SEASON_MONTHS.get(season)
    if not months:
        raise ValueError(f'Unknown season: {season}')

    rain, temp, hum = _monthly_records(lat, lon)

    rain_totals, temp_means, hum_means = [], [], []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        total, temps, hums = 0.0, [], []
        for offset, month in months:
            k = f'{year + offset}{month:02d}'
            rv, tv, hv = rain.get(k), temp.get(k), hum.get(k)
            if None in (rv, tv, hv) or -999 in (rv, tv, hv):
                break
            total += rv * monthrange(year + offset, month)[1]
            temps.append(tv)
            hums.append(hv)
        else:
            rain_totals.append(total)
            temp_means.append(float(np.mean(temps)))
            hum_means.append(float(np.mean(hums)))

    if not rain_totals:
        raise ValueError('No weather records for this location')
    return {'rain_mm': round(float(np.mean(rain_totals))), 'temp_c': round(float(np.mean(temp_means)), 1),
            'humidity': round(float(np.mean(hum_means))), 'years': f'{FIRST_YEAR}-{LAST_YEAR}'}
