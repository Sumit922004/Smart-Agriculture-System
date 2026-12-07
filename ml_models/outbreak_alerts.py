"""
Community disease outbreak alerts: the same disease found by several different farmers near
a farm in the last two weeks, from the app's own Disease Predictor results.

Only reports that are likely to be right count:
  * the photo was classified with at least MIN_CONFIDENCE % confidence and is not "healthy",
  * other farmers have not disputed it more than they confirmed it (Disease Outbreak Map),
  * the farmer who made it has not marked it wrong ("Was this correct?" -> No).
Each farmer counts once per disease, however many photos they upload, and a farmer's own
reports alone never raise an alert for them.

  OUTBREAK_FARMERS or more farmers  -> "outbreak near you" (danger)
  fewer                             -> "reported near you" (info)
"""
import json
import math
from datetime import datetime, timedelta, timezone

import db_manager

RADIUS_KM = 25
DAYS = 14
MIN_CONFIDENCE = 70.0
OUTBREAK_FARMERS = 3
# Crop named in the disease class ("Corn - Common Rust") -> the app's crop keys.
CLASS_CROPS = {'corn': 'maize', 'apple': 'apple', 'potato': 'potato', 'tomato': 'tomato'}


def _km(lat1, lon1, lat2, lon2):
    return math.hypot(lat2 - lat1, (lon2 - lon1) * math.cos(math.radians(lat1))) * 111


def recent_reports(days=DAYS, now=None):
    """Trustworthy infected-leaf reports from the last `days` days, with location."""
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S')
    conn = db_manager.get_db_connection()
    rows = conn.execute(
        '''SELECT p.id, p.user_id, p.latitude, p.longitude, p.outputs, p.created_at,
                  (SELECT COUNT(*) FROM disease_verifications v WHERE v.prediction_id = p.id AND v.vote = 'confirm') AS confirms,
                  (SELECT COUNT(*) FROM disease_verifications v WHERE v.prediction_id = p.id AND v.vote = 'dispute') AS disputes,
                  (SELECT f.verdict FROM prediction_feedback f WHERE f.prediction_id = p.id AND f.user_id = p.user_id) AS own_verdict
           FROM prediction_history p
           WHERE p.module_name = 'Disease Prediction' AND p.latitude IS NOT NULL AND p.longitude IS NOT NULL
             AND p.created_at >= ?''', (since,)).fetchall()
    conn.close()
    reports = []
    for r in rows:
        try:
            out = json.loads(r['outputs'])
        except (TypeError, ValueError):
            continue
        disease = out.get('disease', '')
        if (out.get('status') != 'Infected' or float(out.get('confidence') or 0) < MIN_CONFIDENCE
                or ' - ' not in disease or r['disputes'] > r['confirms'] or r['own_verdict'] == 'no'):
            continue
        crop = CLASS_CROPS.get(disease.split(' - ')[0].strip().lower())
        reports.append({'id': r['id'], 'user_id': r['user_id'], 'lat': r['latitude'], 'lon': r['longitude'],
                        'disease': disease, 'crop': crop, 'confirms': r['confirms'], 'created_at': r['created_at']})
    return reports


def nearby_outbreaks(lat, lon, user_id=None, crops=None, radius_km=RADIUS_KM, days=DAYS, now=None):
    """Diseases reported near (lat, lon), most farmers first:
    [{'disease', 'crop', 'farmers', 'confirms', 'nearest_km', 'outbreak'}]. With `crops`,
    only diseases of those crops."""
    groups = {}
    for r in recent_reports(days, now):
        if crops and r['crop'] not in crops:
            continue
        km = _km(lat, lon, r['lat'], r['lon'])
        if km > radius_km:
            continue
        g = groups.setdefault(r['disease'], {'disease': r['disease'], 'crop': r['crop'], 'users': set(),
                                             'confirms': 0, 'nearest_km': km})
        g['users'].add(r['user_id'])
        g['confirms'] += r['confirms']
        g['nearest_km'] = min(g['nearest_km'], km)
    out = []
    for g in groups.values():
        others = g['users'] - {user_id}
        if not others:
            continue  # only this farmer's own reports
        out.append({'disease': g['disease'], 'crop': g['crop'], 'farmers': len(g['users']), 'others': len(others),
                    'confirms': g['confirms'], 'nearest_km': round(g['nearest_km']),
                    'outbreak': len(g['users']) >= OUTBREAK_FARMERS})
    return sorted(out, key=lambda o: (-o['farmers'], o['nearest_km']))


# Crops a farmer can pick for disease alerts (Notification Settings): those with a weather
# disease rule (disease_risk.py) or a disease the leaf scanner recognises, plus common crops
# so community reports can be matched as the scanner learns more diseases.
ALERT_CROPS = {
    'rice': 'Paddy (rice)', 'wheat': 'Wheat', 'maize': 'Maize', 'potato': 'Potato', 'tomato': 'Tomato',
    'grapes': 'Grapes', 'apple': 'Apple', 'onion': 'Onion', 'cotton': 'Cotton', 'soybean': 'Soybean',
    'chickpea': 'Chana / gram (chickpea)', 'groundnut': 'Groundnut', 'pigeonpeas': 'Tur / arhar (pigeon pea)',
    'sugarcane': 'Sugarcane',
}


def user_farm_alerts(user, lang='en'):
    """Everything for a farmer's saved farm, in `lang`: forecast actions, disease-favouring
    weather for their crops, and disease reports from farmers nearby. None without a farm."""
    from ml_models.weather_alerts import farm_alerts
    if not user or user.get('farm_lat') is None:
        return None
    crops = db_manager.user_crops(user)
    outbreaks = nearby_outbreaks(user['farm_lat'], user['farm_lon'], user_id=user.get('id'), crops=crops or None)
    return farm_alerts(user['farm_lat'], user['farm_lon'], lang, crops=crops, extra_alerts=as_alerts(outbreaks, lang))


def as_alerts(outbreaks, lang='en'):
    """In the weather_alerts alert shape, ready to merge with the forecast alerts."""
    import i18n  # disease names: hand-written glossary
    alerts = []
    for o in outbreaks:
        alerts.append({'kind': 'outbreak', 'severity': 'danger' if o['outbreak'] else 'info',
                       'text_key': 'outbreak' if o['outbreak'] else 'reported_nearby',
                       'params': {'disease': i18n.translate(o['disease'], lang), 'farmers': o['farmers'],
                                  'km': RADIUS_KM, 'days': DAYS, 'confirms': o['confirms']}})
    return alerts
