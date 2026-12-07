import os
import re
import json
import time
from datetime import datetime

import requests
from config import Config

# data.gov.in's "Current Daily Price of Various Commodities from Various
# Markets (Mandi)" dataset -- a well-known public Agmarknet resource id.
RESOURCE_ID = '9ef84268-d588-465a-a308-a864a43d0070'
API_URL = f'https://api.data.gov.in/resource/{RESOURCE_ID}'

# The app's internal crop keys don't always match Agmarknet's commodity
# names -- map the ones that differ; anything not listed falls back to
# Title Case, which matches Agmarknet's naming for most straightforward crops
# (Rice, Maize, Cotton, Banana, Mango, Papaya, Coconut, Coffee, Jute, Orange, Apple).
# Names as the live feed spells them (checked against it in Oct 2026).
COMMODITY_NAME_OVERRIDES = {
    'chickpea': 'Bengal Gram(Gram)(Whole)',
    'kidneybeans': 'Kidney Beans(Rajma)',
    'pigeonpeas': 'Red gram/Arhar/Tur(whole)',
    'mothbeans': 'Moath Dal',
    'mungbean': 'Green Gram(Moong)(Whole)',
    'blackgram': 'Black Gram(Urd Beans)(Whole)',
    'lentil': 'Lentil(Masur)(Whole)',
    'watermelon': 'Water Melon',
    'muskmelon': 'Karbuja(Musk Melon)',
    'rice': 'Paddy(Common)',
    'soybean': 'Soyabean',
    'barley': 'Barley(Jau)',
    'jowar': 'Jowar(Sorghum)',
    'bajra': 'Bajra(Pearl Millet/Cumbu)',
    'ragi': 'Ragi(Finger Millet)',
    'sunflower': 'Sunflower/Sunflower Seed',
    'sesamum': 'Sesamum(Sesame,Gingelly,Til)',
    'chilli': 'Dry Chillies',
    'castor': 'Castor Seed',
}


def _arrival_key(record):
    """Feed dates are dd/mm/yyyy; sort by the real date, not the text."""
    try:
        return datetime.strptime(record['arrival_date'], '%d/%m/%Y')
    except (ValueError, TypeError):
        return datetime.min


_CACHE = {}
_CACHE_SECONDS = 3600  # the feed updates daily; this keeps the slow government API off every page load
_HEADERS = {'User-Agent': 'AgriSmartAI/1.0 (+farm advisory app)'}  # the default python-requests UA gets stalled


def commodity_name(crop):
    return COMMODITY_NAME_OVERRIDES.get(crop.lower().strip(), crop.strip().capitalize())


def fetch_mandi_records(commodity, limit=3000):
    """All of today's raw feed records for one commodity across India (cached for an hour).
    Returns a list, or {'error': message}."""
    if not Config.DATA_GOV_API_KEY:
        return {'error': 'Comparing mandis needs a free DATA_GOV_API_KEY (register at data.gov.in).'}
    key = ('raw', commodity, limit)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_SECONDS:
        return hit[1]
    try:
        r = requests.get(API_URL, headers=_HEADERS, timeout=30, params={
            'api-key': Config.DATA_GOV_API_KEY, 'format': 'json', 'limit': limit, 'filters[commodity]': commodity})
        if r.status_code != 200:
            return {'error': f'Mandi price service returned an error (status {r.status_code}).'}
        records = r.json().get('records', [])
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f'Mandi price API request failed: {e}')
        return {'error': 'Network error while fetching real mandi prices.'}
    _CACHE[key] = (time.time(), records)
    return records


HISTORY_URL = 'https://api.data.gov.in/resource/35985678-0d79-46b4-9ed6-6f13308a1d24'
DAY_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', '_cache', 'mandi_days')


def fetch_mandi_day(commodity_names, day_str):
    """One past day's records ('dd/mm/yyyy') from the daily history dataset, normalised to
    the live feed's field names. Agmarknet renamed commodities over time, so several
    spellings can be passed. Cached for six hours; returns a list ([] on any failure)."""
    key = ('day', tuple(commodity_names), day_str)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < 6 * 3600:
        return hit[1]
    # Past days barely change, so they are kept on disk; days within the last 3 are re-fetched
    # after 6 hours because late reports still arrive for them.
    safe = re.sub(r'[^A-Za-z0-9]+', '_', '_'.join(commodity_names)) + '_' + day_str.replace('/', '-')
    disk = os.path.join(DAY_CACHE_DIR, safe + '.json')
    try:
        day = datetime.strptime(day_str, '%d/%m/%Y')
    except ValueError:
        return []
    if os.path.exists(disk):
        settled = (datetime.now() - day).days > 3
        if settled or time.time() - os.path.getmtime(disk) < 6 * 3600:
            with open(disk, encoding='utf-8') as f:
                out = json.load(f)
            _CACHE[key] = (time.time(), out)
            return out
    out = []
    for name in commodity_names:
        try:
            r = requests.get(HISTORY_URL, headers=_HEADERS, timeout=30, params={
                'api-key': Config.DATA_GOV_API_KEY, 'format': 'json', 'limit': 5000,
                'filters[Commodity]': name, 'filters[Arrival_Date]': day_str})
            if r.status_code != 200:
                return []
            out += [{'state': x.get('State', ''), 'district': x.get('District', ''), 'market': x.get('Market', ''),
                     'arrival_date': x.get('Arrival_Date', ''), 'modal_price': x.get('Modal_Price')}
                    for x in r.json().get('records', [])]
        except (requests.exceptions.RequestException, ValueError):
            return []
    _CACHE[key] = (time.time(), out)
    os.makedirs(DAY_CACHE_DIR, exist_ok=True)
    with open(disk, 'w', encoding='utf-8') as f:
        json.dump(out, f)
    return out


def get_real_mandi_prices(crop, state=None, limit=100):
    key = (crop.lower().strip(), state, limit)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_SECONDS:
        return hit[1]
    result = _fetch_real_mandi_prices(crop, state, limit)
    if 'error' not in result:
        _CACHE[key] = (time.time(), result)
    return result


def _fetch_real_mandi_prices(crop, state=None, limit=100):
    """
    Fetch recent real mandi (market) prices for a crop from data.gov.in's
    Agmarknet dataset. Requires a free DATA_GOV_API_KEY (register at
    data.gov.in). Returns {'error': <message>} on any failure -- missing
    key, network issue, or no matching records -- so callers can fall back
    to the trained forecast model instead of breaking the page.
    """
    api_key = Config.DATA_GOV_API_KEY
    if not api_key:
        return {'error': 'Real mandi prices need a free DATA_GOV_API_KEY (register at data.gov.in). Showing the forecast model only.'}

    commodity = COMMODITY_NAME_OVERRIDES.get(crop.lower().strip(), crop.strip().capitalize())

    params = {
        'api-key': api_key,
        'format': 'json',
        'limit': limit,
        'filters[commodity]': commodity
    }
    if state:
        params['filters[state]'] = state

    try:
        # data.gov.in stalls requests sent with the default python-requests User-Agent.
        response = requests.get(API_URL, params=params, timeout=30,
                                headers={'User-Agent': 'AgriSmartAI/1.0 (+farm advisory app)'})
        if response.status_code != 200:
            return {'error': f'Mandi price service returned an error (status {response.status_code}).'}

        data = response.json()
        records = data.get('records', [])
        if not records:
            return {'error': f'No recent mandi records found for {commodity}. Real data may not be available for every crop/region.'}

        parsed = []
        for r in records:
            try:
                parsed.append({
                    'market': r.get('market', 'Unknown'),
                    'state': r.get('state', ''),
                    'district': r.get('district', ''),
                    'arrival_date': r.get('arrival_date', ''),
                    'min_price': float(r.get('min_price', 0) or 0),
                    'max_price': float(r.get('max_price', 0) or 0),
                    'modal_price': float(r.get('modal_price', 0) or 0),
                })
            except (TypeError, ValueError):
                continue

        if not parsed:
            return {'error': f'Mandi records for {commodity} could not be read (unexpected data format).'}

        parsed = [p for p in parsed if p['modal_price'] > 0]
        if not parsed:
            return {'error': f'Mandi records for {commodity} had no usable prices.'}
        parsed.sort(key=_arrival_key, reverse=True)
        # Median, not mean: one market reporting a very odd price can't drag it.
        modal = sorted(p['modal_price'] for p in parsed)
        mid = len(modal) // 2
        median_modal = modal[mid] if len(modal) % 2 else (modal[mid - 1] + modal[mid]) / 2

        return {
            'commodity': commodity,
            'records': parsed,
            'average_modal_price': round(median_modal, 2),
            'markets': len({(p['state'], p['market']) for p in parsed}),
            'latest_date': parsed[0]['arrival_date'],
        }
    except requests.exceptions.RequestException as e:
        print(f"Mandi price API request failed: {e}")
        return {'error': 'Network error while fetching real mandi prices.'}
    except ValueError:
        return {'error': "The mandi price service's response wasn't valid data."}
