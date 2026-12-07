"""
Live health check for every external connection and every ML model's data
source. Run `python system_check.py`, or open /system-status while logged in.

Each check returns {'name', 'status', 'detail'} where status is:
  ok       - verified live just now
  warn     - works, but with a limitation worth knowing
  missing  - not configured (feature falls back or is disabled)
  fail     - configured but not working
"""
import os
import json
import time
from datetime import datetime

import requests

from config import Config

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, 'ml_models', 'saved_models')
DATASETS_DIR = os.path.join(BASE, 'ml_models', 'datasets')


def _row(name, status, detail):
    return {'name': name, 'status': status, 'detail': detail}


def _csv_rows(filename):
    path = os.path.join(DATASETS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8', errors='ignore') as f:
        return max(0, sum(1 for _ in f) - 1)


def check_env_file():
    path = os.path.join(BASE, '.env')
    if os.path.exists(path):
        return _row('.env file', 'ok', f'Found at {path}')
    return _row('.env file', 'missing', 'No .env next to app.py, so no API keys are loaded.')


def check_weather():
    key = Config.OPENWEATHER_API_KEY
    if not key:
        return _row('Weather (OpenWeatherMap)', 'missing',
                    'OPENWEATHER_API_KEY not set. The Weather page shows SIMULATED numbers.')
    try:
        r = requests.get('https://api.openweathermap.org/data/2.5/weather',
                         params={'q': 'Pune,IN', 'appid': key, 'units': 'metric'}, timeout=8)
    except requests.exceptions.RequestException as e:
        return _row('Weather (OpenWeatherMap)', 'fail', f'Network error: {e}')
    if r.status_code == 401:
        return _row('Weather (OpenWeatherMap)', 'fail',
                    'Key rejected (401). New keys can take up to 2 hours to activate; otherwise re-copy it.')
    if r.status_code != 200:
        return _row('Weather (OpenWeatherMap)', 'fail', f'HTTP {r.status_code}: {r.text[:100]}')
    d = r.json()
    age_min = max(0, int((time.time() - d['dt']) / 60))
    return _row('Weather (OpenWeatherMap)', 'ok',
                f"LIVE. Pune is {d['main']['temp']}C, {d['weather'][0]['description']}, "
                f"humidity {d['main']['humidity']}% (station reading from {age_min} min ago).")


def check_mandi():
    key = Config.DATA_GOV_API_KEY
    if not key:
        return _row('Mandi prices (data.gov.in)', 'missing',
                    'DATA_GOV_API_KEY not set. Price page shows the forecast model only, no real market prices.')
    from ml_models.mandi_price_service import get_real_mandi_prices
    res = get_real_mandi_prices('rice', limit=5)
    if 'error' in res:
        return _row('Mandi prices (data.gov.in)', 'fail', res['error'])
    newest = res['records'][0]
    return _row('Mandi prices (data.gov.in)', 'ok',
                f"LIVE. {len(res['records'])} recent records, newest {newest['arrival_date']} at "
                f"{newest['market']} ({newest['state']}), modal Rs {newest['modal_price']}/quintal.")


def check_gemini():
    key = Config.GEMINI_API_KEY
    if not key:
        return _row('Chatbot / soil-report OCR (Gemini)', 'missing',
                    'GEMINI_API_KEY not set. Chatbot uses offline answers; soil-photo scan is disabled.')
    try:
        r = requests.get('https://generativelanguage.googleapis.com/v1beta/models',
                         params={'key': key}, timeout=8)
    except requests.exceptions.RequestException as e:
        return _row('Chatbot / soil-report OCR (Gemini)', 'fail', f'Network error: {e}')
    if r.status_code == 200:
        return _row('Chatbot / soil-report OCR (Gemini)', 'ok', 'Key accepted by Google.')
    return _row('Chatbot / soil-report OCR (Gemini)', 'fail', f'HTTP {r.status_code}: key rejected or expired.')


def check_twilio():
    sid, token = Config.TWILIO_ACCOUNT_SID, Config.TWILIO_AUTH_TOKEN
    if not (sid and token):
        return _row('SMS / WhatsApp alerts (Twilio)', 'missing', 'Twilio credentials not set. Alerts stay in the web app only.')
    try:
        r = requests.get(f'https://api.twilio.com/2010-04-01/Accounts/{sid}.json', auth=(sid, token), timeout=8)
    except requests.exceptions.RequestException as e:
        return _row('SMS / WhatsApp alerts (Twilio)', 'fail', f'Network error: {e}')
    if r.status_code == 200:
        return _row('SMS / WhatsApp alerts (Twilio)', 'ok', f"Account active ({r.json().get('status')}).")
    return _row('SMS / WhatsApp alerts (Twilio)', 'fail', f'HTTP {r.status_code}: credentials rejected.')


def check_models():
    rows = []

    smeta_path = os.path.join(MODELS_DIR, 'crop_suitability_meta.json')
    if os.path.exists(smeta_path):
        with open(smeta_path, encoding='utf-8') as f:
            sm = json.load(f)
        res = sm['results']['trained model']
        rows.append(_row('Crop Recommendation model', 'ok',
                         f"With a location: trained on which of {len(sm['crops'])} field crops are really established in "
                         f"{sm['districts']} districts, using real climate. On unseen districts {res['top3_precision'] * 100:.0f}% of its "
                         f"top 3 picks are really grown there (popularity guess: {sm['results']['popularity']['top3_precision'] * 100:.0f}%). "
                         f"Fruit crops use FAO climate fit. Without a location: soil-only model on {_csv_rows('crop_recommendation.csv')} real records."))
    else:
        crop_real = _csv_rows('crop_recommendation.csv')
        rows.append(_row('Crop Recommendation model', 'warn' if crop_real else 'fail',
                         f'Soil-only model on {crop_real} REAL records (22 crops); location model not trained.' if crop_real
                         else 'Real dataset file missing.'))

    rows.append(_row('Fertilizer advice', 'warn',
                     'Chosen by a transparent soil-test rule (which nutrient is furthest below the crop\'s need); '
                     'prices from official 2024 MRPs (urea: government-fixed). The 99-record ML model is only a cross-check, '
                     'as it often contradicted the soil test. Doses are a rough guide: exact doses need the Soil Health Card or KVK.'))

    ymeta_path = os.path.join(MODELS_DIR, 'district_yield_meta.json')
    if os.path.exists(ymeta_path):
        with open(ymeta_path, encoding='utf-8') as f:
            ym = json.load(f)
        rows.append(_row('Yield model', 'ok',
                         f"Trained on {ym['rows']:,} REAL district records ({ym['districts']} districts, {len(ym['per_crop'])} crops, "
                         f"{ym['years'][0]}-{ym['years'][1]}) with real season weather. On unseen districts it is typically within "
                         f"{ym['overall_median_error_pct']}% (crop-average guess: {ym['baseline_median_error_pct']}%). "
                         f"Needs a farm location; other crops use a labelled estimate."))
    else:
        yld = _csv_rows('yield_data.csv')
        rows.append(_row('Yield model', 'warn' if yld else 'fail',
                         f'Trained on {yld} REAL national FAOSTAT records only (no district detail).' if yld
                         else 'Real dataset file missing.'))

    meta_path = os.path.join(MODELS_DIR, 'disease_model_meta.json')
    if os.path.exists(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            m = json.load(f)
        done = m.get('status') == 'complete'
        if 'field_accuracy' in m:
            rows.append(_row('Disease CNN', 'ok' if m['field_accuracy'] >= 0.6 else 'warn',
                             f"Trained on {m['images']:,} REAL leaf photos ({m['trained_on']}). Accuracy on unseen photos: "
                             f"{m['lab_accuracy'] * 100:.1f}% on lab photos, {m['field_accuracy'] * 100:.1f}% on real field photos"
                             + (f" ({m['field_accuracy_crop_given'] * 100:.1f}% when the farmer picks the crop)"
                                if 'field_accuracy_crop_given' in m else '')
                             + f"; {m['field_test_photos']} field photos, {m['field_classes_tested']} of 12 diseases. "
                             f"Weakest in the field: tomato and potato early blight. Updated {m['updated']}."))
        else:
            rows.append(_row('Disease CNN', 'ok' if done else 'warn',
                             f"Trained on {m['images']} REAL PlantVillage photos, validation accuracy {m['val_accuracy'] * 100:.1f}% "
                             f"(epoch {m['epoch']}, {'finished' if done else 'training still in progress'}, updated {m['updated']})."))
    else:
        rows.append(_row('Disease CNN', 'fail',
                         'Still the OLD placeholder trained on random noise. Real-data training has not finished yet.'))

    pmeta_path = os.path.join(MODELS_DIR, 'price_forecast_meta.json')
    if os.path.exists(pmeta_path):
        with open(pmeta_path, encoding='utf-8') as f:
            pm = json.load(f)
        r3 = pm['results']['h3']
        r6 = pm['results']['h6']
        rows.append(_row('Price outlook model', 'ok',
                         f"REAL monthly mandi prices (data.gov.in / Agmarknet, 2015-{pm['latest_month']}) for {len(pm['crops'])} crops. "
                         f"On unseen 2024-26 data the outlook was off by {r3['ours_mae_pct']}% at 3 months and {r6['ours_mae_pct']}% at 6 months "
                         f"(assuming no change: {r3['no_change_mae_pct']}% / {r6['no_change_mae_pct']}%). Very volatile crops (onion, potato, orange) "
                         f"show wide ranges. Crops without mandi history: rough estimate, labelled."))
    else:
        rows.append(_row('Price forecast model', 'fail',
                         'SYNTHETIC. No real historical price dataset has been trained on.'))
    return rows


def check_cultivation_costs():
    path = os.path.join(os.path.dirname(MODELS_DIR), 'datasets', 'cultivation_costs.json')
    if not os.path.exists(path):
        return _row('Crop profit: official costs', 'fail',
                    'No cost table. Run: python -m ml_models.data_prep.build_cultivation_costs')
    with open(path, encoding='utf-8') as f:
        c = json.load(f)
    seasons = sorted({v['season'] for v in c['national'].values()})
    return _row('Crop profit: official costs', 'ok',
                f"CACP cost of production (A2+FL) for {len(c['national'])} crops, latest seasons {', '.join(seasons)}, "
                f"state adjustments for {len(c['state_ratio'])} crops (data.gov.in, built {c['built']}). "
                "Onion and potato only have 2013-18 costs, so they are shown with income only.")


def check_schemes():
    from ml_models.schemes import SCHEMES, CHECKED
    age = (datetime.now() - datetime.strptime(CHECKED, '%d %b %Y')).days
    status = 'ok' if age <= 180 else 'warn'
    return _row('Government scheme guide', status,
                f"{len(SCHEMES)} central schemes, each checked against its official page on {CHECKED} ({age} days ago)."
                + (' Re-check amounts and rules: schemes change every budget.' if status == 'warn' else ''))


def check_feedback():
    try:
        from db_manager import feedback_summary
        s = feedback_summary()
    except Exception as e:
        return _row('Farmer feedback', 'fail', f'Could not read feedback: {e}')
    if not s:
        return _row('Farmer feedback', 'warn', 'No "Was this correct?" ratings yet. Track records appear after 5 ratings per page.')
    parts = [f"{m}: {v['yes']}/{v['total']} correct" for m, v in sorted(s.items())]
    return _row('Farmer feedback', 'ok', 'Ratings so far - ' + '; '.join(parts) + '.')


def run_checks():
    return ([check_env_file(), check_weather(), check_mandi(), check_gemini(), check_twilio()] + check_models()
            + [check_cultivation_costs(), check_schemes(), check_feedback()])


if __name__ == '__main__':
    icons = {'ok': '[ OK ]', 'warn': '[WARN]', 'missing': '[ -- ]', 'fail': '[FAIL]'}
    print(f"System check, {datetime.now():%Y-%m-%d %H:%M}\n")
    for r in run_checks():
        print(f"{icons[r['status']]} {r['name']}\n        {r['detail']}\n")
