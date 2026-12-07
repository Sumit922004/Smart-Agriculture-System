"""
Builds ml_models/datasets/mandi_history_monthly.csv: real monthly MANDI (wholesale)
prices per crop for all-India, from data.gov.in's "Variety-wise Daily Market Prices
Data of Commodity" (Agmarknet, Ministry of Agriculture; Govt. Open Data Licence).

For each crop and month it takes one mid-month trading day (15th, or the nearest day
with reports) and records the median modal price across every mandi that reported,
plus the spread and how many markets reported. Agmarknet renamed commodities over the
years, so each crop is queried under both its old and new names and combined.

Needs DATA_GOV_API_KEY in .env. Resumable: completed (crop, month) rows are skipped.
Run: python -m ml_models.data_prep.download_mandi_history [--max-seconds N]
"""
import os
import sys
import csv
import time
import threading
from datetime import date
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import Config

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets', 'mandi_history_monthly.csv')
URL = 'https://api.data.gov.in/resource/35985678-0d79-46b4-9ed6-6f13308a1d24'
HEADERS = {'User-Agent': 'AgriSmartAI/1.0 (+farm advisory app)'}
FIRST = (2015, 1)
DAYS_TO_TRY = (15, 14, 16, 13, 17)
FIELDS = ['crop', 'month', 'day', 'median', 'p25', 'p75', 'records', 'markets', 'states']

# Old and new Agmarknet spellings; history lives mostly under the old ones.
CROP_NAMES = {
    'rice': ['Paddy(Dhan)(Common)', 'Paddy(Common)'],
    'wheat': ['Wheat'], 'maize': ['Maize'], 'barley': ['Barley (Jau)', 'Barley(Jau)'],
    'chickpea': ['Bengal Gram(Gram)(Whole)'],
    'pigeonpeas': ['Arhar (Tur/Red Gram)(Whole)', 'Red gram/Arhar/Tur(whole)'],
    'mungbean': ['Green Gram (Moong)(Whole)', 'Green Gram(Moong)(Whole)'],
    'blackgram': ['Black Gram (Urd Beans)(Whole)', 'Black Gram(Urd Beans)(Whole)'],
    'lentil': ['Lentil (Masur)(Whole)', 'Lentil(Masur)(Whole)'],
    'mothbeans': ['Moath Dal'],
    'groundnut': ['Groundnut'], 'cotton': ['Cotton'], 'jute': ['Jute'],
    'banana': ['Banana'], 'mango': ['Mango'], 'papaya': ['Papaya'], 'grapes': ['Grapes'],
    'orange': ['Orange'], 'apple': ['Apple'], 'pomegranate': ['Pomegranate'], 'coconut': ['Coconut'],
    'watermelon': ['Water Melon'], 'muskmelon': ['Karbuja(Musk Melon)'],
    'potato': ['Potato'], 'onion': ['Onion'],
    # Not collected: sugarcane (sold to mills at a fixed price), tobacco (auctions) and
    # coffee have too few mandi records to build a monthly price series.
    # Collected from 2023 only (see RECENT_FIRST): for the crop-profit comparison, which
    # uses the last two harvests' prices.
    'jowar': ['Jowar(Sorghum)'], 'bajra': ['Bajra(Pearl Millet/Cumbu)'],
    'ragi': ['Ragi (Finger Millet)', 'Ragi(Finger Millet)'], 'soybean': ['Soyabean'], 'mustard': ['Mustard'],
    'sunflower': ['Sunflower', 'Sunflower/Sunflower Seed'], 'sesamum': ['Sesamum(Sesame,Gingelly,Til)'],
    'castor': ['Castor Seed'], 'linseed': ['Linseed'], 'turmeric': ['Turmeric'],
    'chilli': ['Dry Chillies', 'Chili Red'],
}
RECENT_FIRST = {c: (2023, 1) for c in ('jowar', 'bajra', 'ragi', 'soybean', 'mustard', 'sunflower', 'sesamum',
                                        'castor', 'linseed', 'turmeric', 'chilli')}


def fetch(name, day_str):
    for attempt in range(5):
        try:
            r = requests.get(URL, headers=HEADERS, timeout=60, params={
                'api-key': Config.DATA_GOV_API_KEY, 'format': 'json', 'limit': 5000,
                'filters[Commodity]': name, 'filters[Arrival_Date]': day_str})
            if r.status_code == 200:
                return r.json().get('records', [])
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            return []
        except (requests.exceptions.RequestException, ValueError):
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f'API kept failing for {name} {day_str}')


def month_row(crop, y, m):
    for d in DAYS_TO_TRY:
        day_str = f'{d:02d}/{m:02d}/{y}'
        recs = [r for name in CROP_NAMES[crop] for r in fetch(name, day_str)]
        prices = []
        for r in recs:
            try:
                p = float(r.get('Modal_Price') or 0)
            except ValueError:
                continue
            if p > 0:
                prices.append((p, r.get('State', ''), r.get('Market', '')))
        if len(prices) >= 3:
            vals = np.array([p for p, _, _ in prices])
            med = np.median(vals)
            keep = [(p, s, mk) for p, s, mk in prices if med / 4 <= p <= med * 4]  # drop unit errors
            vals = np.array([p for p, _, _ in keep])
            return {'crop': crop, 'month': f'{y}-{m:02d}-01', 'day': day_str, 'median': round(float(np.median(vals)), 1),
                    'p25': round(float(np.percentile(vals, 25)), 1), 'p75': round(float(np.percentile(vals, 75)), 1),
                    'records': len(keep), 'markets': len({(s, mk) for _, s, mk in keep}),
                    'states': len({s for _, s, _ in keep})}
    return {'crop': crop, 'month': f'{y}-{m:02d}-01', 'day': '', 'median': '', 'p25': '', 'p75': '',
            'records': 0, 'markets': 0, 'states': 0}


def main(budget):
    if not Config.DATA_GOV_API_KEY:
        raise SystemExit('DATA_GOV_API_KEY is not set in .env')
    deadline = time.time() + budget
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            done = {(r['crop'], r['month']) for r in csv.DictReader(f)}
    today = date.today()
    months = [(y, m) for y in range(FIRST[0], today.year + 1) for m in range(1, 13)
              if (y, m) >= FIRST and (y, m) <= (today.year, today.month)]
    todo = [(c, y, m) for c in CROP_NAMES for y, m in months
            if (y, m) >= RECENT_FIRST.get(c, FIRST) and (c, f'{y}-{m:02d}-01') not in done]
    print(f'{len(done)} crop-months done, {len(todo)} to go', flush=True)

    lock = threading.Lock()
    new_file = not os.path.exists(OUT)
    out = open(OUT, 'a', newline='', encoding='utf-8')
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    count = [0]

    def work(job):
        if time.time() > deadline:
            return
        try:
            row = month_row(*job)
        except RuntimeError as e:
            print(f'  skipped for now (retried next run): {e}', flush=True)
            return
        with lock:
            writer.writerow(row)
            out.flush()
            count[0] += 1
            if count[0] % 100 == 0:
                print(f'  {count[0]} done', flush=True)

    try:
        with ThreadPoolExecutor(max_workers=5) as ex:
            list(ex.map(work, todo))
    finally:
        out.close()
    left = len(todo) - count[0]
    print(f'Saved {count[0]} crop-months this run. Remaining: {left}', flush=True)
    sys.exit(0 if left == 0 else 3)


if __name__ == '__main__':
    main(int(sys.argv[sys.argv.index('--max-seconds') + 1]) if '--max-seconds' in sys.argv else 520)
