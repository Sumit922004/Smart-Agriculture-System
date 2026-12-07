"""
Weather action alerts for a farm, from the REAL OpenWeatherMap 5-day / 3-hour forecast
at the farm's coordinates. Each alert tells the farmer what to do, not just the weather.

Thresholds (standard agronomy / India Meteorological Department practice):
  * Don't spray:  rain probability >= 50% or >= 1 mm rain in the next 24 h (washes off sprays),
                  or daytime wind >= 15 km/h / gusts >= 20 km/h (spray drift)
  * Spray window: a daytime slot in the next 3 days with < 20% rain chance, no rain,
                  wind < 10 km/h and temperature < 30 C
  * Heavy rain:   >= 64.5 mm in a day (IMD "heavy rainfall")
  * Hold urea:    >= 20 mm rain expected within 48 h (nitrogen runs off / leaches)
  * Skip irrigation: >= 10 mm rain expected within 48 h
  * Frost:        minimum <= 4 C
  * Heat:         maximum >= 40 C (IMD heatwave threshold for the plains); >= 37 C "very hot"
"""
import time
from datetime import datetime, timedelta, timezone

import requests

from config import Config
from ml_models.alert_i18n import fmt_updated, render_alert
from ml_models.disease_risk import disease_risk_alerts

FORECAST_URL = 'https://api.openweathermap.org/data/2.5/forecast'
DAYTIME = range(6, 19)


def fetch_forecast(lat, lon):
    key = Config.OPENWEATHER_API_KEY
    if not key:
        return {'error': 'Weather alerts need the OpenWeatherMap key (OPENWEATHER_API_KEY).'}
    try:
        r = requests.get(FORECAST_URL, params={'lat': lat, 'lon': lon, 'appid': key, 'units': 'metric'}, timeout=10)
        if r.status_code != 200:
            return {'error': f'The weather service returned an error (status {r.status_code}).'}
        return r.json()
    except (requests.exceptions.RequestException, ValueError):
        return {'error': "The weather service didn't respond. Please try again shortly."}


def _slots(data):
    tz = timezone(timedelta(seconds=data.get('city', {}).get('timezone', 19800)))
    out = []
    for s in data.get('list', []):
        out.append({
            'time': datetime.fromtimestamp(s['dt'], tz),
            'temp': s['main']['temp'], 'tmin': s['main'].get('temp_min', s['main']['temp']),
            'tmax': s['main'].get('temp_max', s['main']['temp']),
            'wind_kmh': s.get('wind', {}).get('speed', 0) * 3.6,
            'gust_kmh': s.get('wind', {}).get('gust', 0) * 3.6,
            'pop': s.get('pop', 0), 'rain': s.get('rain', {}).get('3h', 0.0),
            'humidity': s['main'].get('humidity', 0),
        })
    return out, tz


_CACHE = {}


def farm_alerts(lat, lon, lang='en', crops=(), extra_alerts=()):
    """{'alerts': [...most urgent first], 'place': str, 'updated': str} or {'error': str},
    with the alert text in `lang`. `crops` turns on the crop disease-risk rules
    (disease_risk.py); `extra_alerts` (e.g. community outbreak reports) are merged in.
    The forecast is cached for 30 minutes per location (it updates every 3 hours)."""
    key = (round(lat, 2), round(lon, 2))
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < 1800:
        data = hit[1]
    else:
        data = fetch_forecast(lat, lon)
        if 'error' in data:
            return data
        _CACHE[key] = (time.time(), data)
    return localize(alerts_from_forecast(data, crops=crops, extra_alerts=extra_alerts), lang)


def localize(result, lang='en'):
    """Re-render each alert's title and message from the hand-written text for `lang`."""
    if 'error' in result:
        return result
    alerts = []
    for a in result['alerts']:
        title, message = render_alert(a['text_key'], a['params'], lang)
        alerts.append({**a, 'title': title, 'message': message})
    return {**result, 'alerts': alerts, 'updated': fmt_updated(result['updated_at'], lang), 'lang': lang}


def as_dashboard_alerts(result):
    """Convert to the dashboard / SMS alert shape: {'type', 'category', 'message'}."""
    if not result or 'error' in result:
        return []
    kind = {'danger': 'danger', 'warning': 'warning', 'info': 'info', 'success': 'success'}
    return [{'type': kind[a['severity']], 'category': a['title'], 'message': a['message']} for a in result['alerts']]


def alerts_from_forecast(data, now=None, crops=(), extra_alerts=()):
    slots, tz = _slots(data)
    if not slots:
        return {'error': 'No forecast data for this location.'}
    now = now or datetime.now(tz)
    in24 = [s for s in slots if s['time'] <= now + timedelta(hours=24)]
    in48 = [s for s in slots if s['time'] <= now + timedelta(hours=48)]
    alerts = list(extra_alerts) + disease_risk_alerts(slots, now, crops)

    def add(kind, severity, text_key=None, **params):
        alerts.append({'kind': kind, 'severity': severity, 'text_key': text_key or kind, 'params': params})

    # Spraying: rain or wind in the next 24 hours, otherwise the next good window.
    wet = next((s for s in in24 if s['pop'] >= 0.5 or s['rain'] >= 1), None)
    windy = next((s for s in in24 if s['time'].hour in DAYTIME and (s['wind_kmh'] >= 15 or s['gust_kmh'] >= 20)), None)
    if wet:
        add('no_spray', 'warning', when=wet['time'], pop=round(wet['pop'] * 100))
    if windy:
        add('no_spray_wind', 'warning', when=windy['time'], speed=round(max(windy['wind_kmh'], windy['gust_kmh'])))

    def rain_free_after(slot, hours=12):
        # Sprays need several dry hours to stick to the leaf.
        return not any(s['time'] > slot['time'] and s['time'] <= slot['time'] + timedelta(hours=hours)
                       and (s['pop'] >= 0.5 or s['rain'] >= 1) for s in slots)

    window = next((s for s in slots if s['time'] <= now + timedelta(days=3) and s['time'] > now
                   and s['time'].hour in DAYTIME and s['pop'] < 0.2 and s['rain'] == 0
                   and s['wind_kmh'] < 10 and s['temp'] < 30 and rain_free_after(s)), None)
    if window:
        add('spray_window', 'success', when=window['time'], temp=round(window['temp']),
            wind=round(window['wind_kmh']), pop=round(window['pop'] * 100))

    # Rain amounts by local calendar day, and over the next 48 hours.
    by_day = {}
    for s in slots:
        by_day[s['time'].date()] = by_day.get(s['time'].date(), 0.0) + s['rain']
    heavy = [(d, mm) for d, mm in sorted(by_day.items()) if mm >= 64.5]
    if heavy:
        d, mm = heavy[0]
        add('heavy_rain', 'danger', day=d, mm=round(mm))
    rain48 = sum(s['rain'] for s in in48)
    if rain48 >= 20:
        add('hold_urea', 'warning', mm=round(rain48))
    if rain48 >= 10:
        add('skip_irrigation', 'info', mm=round(rain48))

    muggy = [s for s in in48 if s['humidity'] >= 85 and 20 <= s['temp'] <= 30]
    if len(muggy) >= 6:  # 6 three-hour slots = 18 hours of leaf-wetness weather
        add('fungal_risk', 'warning', hours=len(muggy) * 3,
            humidity=round(sum(s['humidity'] for s in muggy) / len(muggy)))

    tmin = min(slots, key=lambda s: s['tmin'])
    tmax = max(slots, key=lambda s: s['tmax'])
    if tmin['tmin'] <= 4:
        add('frost', 'danger', when=tmin['time'], t=round(tmin['tmin']))
    if tmax['tmax'] >= 40:
        add('heat', 'danger', 'heatwave', when=tmax['time'], t=round(tmax['tmax']))
    elif tmax['tmax'] >= 37:
        add('heat', 'warning', 'very_hot', when=tmax['time'], t=round(tmax['tmax']))

    if not alerts or all(a['kind'] == 'spray_window' for a in alerts):
        add('all_clear', 'success')

    order = {'danger': 0, 'warning': 1, 'info': 2, 'success': 3}
    alerts.sort(key=lambda a: order[a['severity']])
    return localize({'alerts': alerts, 'place': data.get('city', {}).get('name', ''), 'updated_at': now}, 'en')


def alerts_as_text(result, farm_name=''):
    """Short plain-text version for SMS / WhatsApp, in the result's language."""
    if 'error' in result:
        return None
    head = render_alert('sms_head', {}, result.get('lang', 'en'))[0] + (f" ({farm_name})" if farm_name else '') + ':'
    lines = [f"- {a['title']} — {a['message']}" for a in result['alerts'][:4]]
    return '\n'.join([head] + lines)
