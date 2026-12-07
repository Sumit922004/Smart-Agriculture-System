"""
Crop suitability from real data, shared by training and the live app so both
compute features identically.

  * FAO EcoCrop requirement ranges (temperature, rainfall, pH, growing period)
    -> datasets/ecocrop_requirements.csv
  * A climate profile from 12 monthly means (rain mm/month, temperature C)
  * The trained location model (train_crop_suitability.py), which learned from
    which crops are actually established in 644 Indian districts.
"""
import os
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ECOCROP_PATH = os.path.join(HERE, 'datasets', 'ecocrop_requirements.csv')
MODEL_PATH = os.path.join(HERE, 'saved_models', 'crop_suitability_model.joblib')
META_PATH = os.path.join(HERE, 'saved_models', 'crop_suitability_meta.json')
SHARES_PATH = os.path.join(HERE, 'datasets', 'district_crop_shares.csv')
COORDS_PATH = os.path.join(HERE, 'datasets', 'district_coords.csv')

# App crop key -> EcoCrop scientific name (exact record).
ECOCROP_SPECIES = {
    'rice': 'Oryza sativa', 'maize': 'Zea mays', 'wheat': 'Triticum aestivum', 'barley': 'Hordeum vulgare',
    'chickpea': 'Cicer arietinum', 'pigeonpeas': 'Cajanus cajan', 'mungbean': 'Vigna radiata',
    'blackgram': 'Vigna mungo', 'lentil': 'Lens culinaris', 'mothbeans': 'Vigna aconitifolia',
    'kidneybeans': 'Phaseolus vulgaris', 'groundnut': 'Arachis hypogaea', 'sugarcane': 'Saccharum officinarum',
    'cotton': 'Gossypium hirsutum', 'jute': 'Corchorus capsularis', 'tobacco': 'Nicotiana tabacum',
    'banana': 'Musa acuminata', 'mango': 'Mangifera indica', 'papaya': 'Carica papaya', 'grapes': 'Vitis vinifera',
    'orange': 'Citrus sinensis', 'apple': 'Malus domestica', 'pomegranate': 'Punica granatum',
    'coconut': 'Cocos nucifera', 'coffee': 'Coffea arabica', 'watermelon': 'Citrullus lanatus',
    'muskmelon': 'Cucumis melo', 'soybean': 'Glycine max', 'potato': 'Solanum tuberosum', 'onion': 'Allium cepa',
    'jowar': 'Sorghum bicolor', 'bajra': 'Pennisetum glaucum', 'ragi': 'Eleusine coracana ssp. coracana',
    'mustard': 'Brassica juncea', 'sunflower': 'Helianthus annuus', 'sesamum': 'Sesamum indicum',
    'turmeric': 'Curcuma longa', 'chilli': 'Capsicum annuum', 'castor': 'Ricinus communis',
    'linseed': 'Linum usitatissimum',
}
# EcoCrop has no growing-period length for these; typical durations used instead.
GROWING_DAYS_FALLBACK = {'watermelon': (80, 110)}
# EcoCrop ranges don't capture winter chilling. Temperate fruit needs a cold month
# to set fruit, so without one the climate fit is zero however mild the rest of the year is.
WINTER_CHILL_MAX_C = {'apple': 10.0}
# FAO pH ranges are conservative (e.g. pearl millet thrives on Rajasthan's alkaline soils
# outside its listed range), so pH adjusts the ranking modestly rather than dominating it.
PH_WEIGHT = 0.25

CLIMATE_FEATURES = ['annual_rain', 'kharif_rain', 'rabi_rain', 'temp_mean', 'temp_min_month', 'temp_max_month']

_eco = None


def ecocrop():
    global _eco
    if _eco is None:
        _eco = pd.read_csv(ECOCROP_PATH).set_index('crop')
    return _eco


def trapezoid(x, lo, opt_lo, opt_hi, hi):
    """EcoCrop-style suitability: 0 outside [lo, hi], 1 inside [opt_lo, opt_hi], linear between."""
    if any(pd.isna(v) for v in (lo, opt_lo, opt_hi, hi)):
        return np.nan
    if x <= lo or x >= hi:
        return 0.0
    if opt_lo <= x <= opt_hi:
        return 1.0
    if x < opt_lo:
        return (x - lo) / max(opt_lo - lo, 1e-6)
    return (hi - x) / max(hi - opt_hi, 1e-6)


def climate_features(rain12, temp12):
    """rain12: mm per calendar month (Jan..Dec), temp12: mean C per month."""
    rain12, temp12 = np.asarray(rain12, float), np.asarray(temp12, float)
    return {
        'annual_rain': float(rain12.sum()),
        'kharif_rain': float(rain12[5:9].sum()),                         # Jun-Sep
        'rabi_rain': float(rain12[[10, 11, 0, 1, 2]].sum()),             # Nov-Mar
        'temp_mean': float(temp12.mean()),
        'temp_min_month': float(temp12.min()),
        'temp_max_month': float(temp12.max()),
    }


def ecocrop_climate(crop, rain12, temp12):
    """(temp_score, rain_score, best_start_month 1-12) for a crop under a monthly climate.
    Temperature is judged over the crop's best growing window, as EcoCrop does."""
    r = ecocrop().loc[crop]
    gmin, gmax = GROWING_DAYS_FALLBACK.get(crop, (r['GMIN'], r['GMAX']))
    months = int(np.clip(round(((gmin + gmax) / 2) / 30), 1, 12))
    temp12 = np.asarray(temp12, float)
    opt_mid = (r['TOPMN'] + r['TOPMX']) / 2
    best, best_gap, best_start = 0.0, None, None
    for start in range(12):
        window_temp = temp12[[(start + i) % 12 for i in range(months)]].mean()
        s = trapezoid(window_temp, r['TMIN'], r['TOPMN'], r['TOPMX'], r['TMAX'])
        gap = abs(window_temp - opt_mid)
        # Several windows often tie at a perfect score; prefer the one nearest the optimum.
        if s > best or (s == best and s > 0 and gap < best_gap):
            best, best_gap, best_start = s, gap, start + 1
    if crop in WINTER_CHILL_MAX_C and temp12.min() > WINTER_CHILL_MAX_C[crop]:
        best = 0.0
    rain = trapezoid(float(np.sum(rain12)), r['RMIN'], r['ROPMN'], r['ROPMX'], r['RMAX'])
    return best, rain, best_start


def ph_fit(crop, ph):
    r = ecocrop().loc[crop]
    return trapezoid(ph, r['PHMIN'], r['PHOPMN'], r['PHOPMX'], r['PHMAX'])


def feature_row(crop, crop_code, lat, lon, rain12, temp12):
    t_score, r_score, _ = ecocrop_climate(crop, rain12, temp12)
    row = {'crop_code': crop_code, 'lat': lat, 'lon': lon, **climate_features(rain12, temp12),
           'eco_temp': t_score, 'eco_rain': r_score, 'eco_min': min(t_score, r_score)}
    return row


FEATURES = ['crop_code', 'lat', 'lon'] + CLIMATE_FEATURES + ['eco_temp', 'eco_rain', 'eco_min']


# ------------------------------------------------------------------ inference
_bundle = None
_shares = None


def load_model():
    global _bundle
    if _bundle is None and os.path.exists(MODEL_PATH):
        import joblib
        _bundle = joblib.load(MODEL_PATH)
        with open(META_PATH, encoding='utf-8') as f:
            _bundle['meta'] = json.load(f)
    return _bundle


FRUIT_AND_OTHER_CROPS = ['apple', 'coffee', 'grapes', 'kidneybeans', 'mango', 'muskmelon', 'orange',
                         'papaya', 'pomegranate', 'watermelon']
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
FEATURE_GROUPS = {'Location (what nearby areas grow)': ['lat', 'lon'], 'Crop type': ['crop_code'],
                  'Rainfall pattern': ['annual_rain', 'kharif_rain', 'rabi_rain'],
                  'Temperature pattern': ['temp_mean', 'temp_min_month', 'temp_max_month'],
                  'FAO climate fit': ['eco_temp', 'eco_rain', 'eco_min']}
_seasons = None


def _main_season(state, district, crop):
    """The season this crop is mostly grown in, in this district if recorded, else nationally."""
    global _seasons
    if _seasons is None:
        d = pd.read_csv(os.path.join(HERE, 'datasets', 'district_yield_data.csv'),
                        usecols=['state', 'district', 'crop', 'season'])
        local = d.groupby(['state', 'district', 'crop'])['season'].agg(lambda s: s.mode().iat[0]).to_dict()
        national = d.groupby('crop')['season'].agg(lambda s: s.mode().iat[0]).to_dict()
        _seasons = (local, national)
    local, national = _seasons
    return local.get((state, district.upper(), crop)) or national.get(crop)


def _fit_word(score):
    return 'good' if score >= 0.8 else 'fair' if score >= 0.4 else 'poor'


def recommend_for_location(lat, lon, ph, top_n=3):
    """Rank field crops for a location with the trained model, attach real evidence,
    and list climate-suited fruit/other crops separately. Raises on missing model
    or weather-service failure, so the caller can fall back."""
    from ml_models.season_weather import monthly_climatology, typical_season_weather
    from ml_models.yield_prediction import predict_crop_yield

    bundle = load_model()
    if not bundle:
        raise FileNotFoundError('Crop suitability model is not trained yet.')
    # The model learned from uncorrected grid climate, so it gets the same; the
    # elevation-corrected climate describes the real place for people and fruit crops.
    rain12, temp12, _ = monthly_climatology(lat, lon)
    _, real_temp12, _ = monthly_climatology(lat, lon, correct_elevation=True)
    near = nearest_district(lat, lon)

    rows = [feature_row(c, i, lat, lon, rain12, temp12) for i, c in enumerate(bundle['crops'])]
    probs = bundle['model'].predict_proba(pd.DataFrame(rows)[bundle['features']])[:, 1]

    ranked = []
    for crop, p in zip(bundle['crops'], probs):
        phs = ph_fit(crop, ph)
        phs = 1.0 if pd.isna(phs) else phs
        score = float(p) * (1 - PH_WEIGHT + PH_WEIGHT * phs)
        # Physical limit check on the real (elevation-corrected) temperature: in hills the
        # model's ~50 km grid climate is too warm, so it can suggest e.g. coconut in Ooty.
        score *= max(0.1, min(1.0, ecocrop_climate(crop, rain12, real_temp12)[0] / 0.3))
        ranked.append((score, crop, float(p), phs))
    ranked.sort(reverse=True)

    picks = []
    for score, crop, p, phs in ranked[:top_n]:
        t_score, r_score, _ = ecocrop_climate(crop, rain12, real_temp12)
        eco = ecocrop().loc[crop]
        share = near['shares'].get(crop, 0.0)
        season = _main_season(near['state'], near['district'], crop)
        parts = [f"<strong>Grown in similar areas:</strong> the model gives {round(p * 100)}% likelihood that {crop} "
                 f"is an established crop here, learned from real records of {bundle['meta']['districts']} districts."]
        if share >= 0.1:
            parts.append(f"In {near['district']} district ({near['km']} km away) it covers about "
                         f"{share:.1f}% of the farmland"
                         f"{', grown year-round' if season == 'Whole Year' else f', mostly in the {season} season' if season else ''}.")
        parts.append(f"<strong>Climate:</strong> {_fit_word(t_score)} temperature fit and {_fit_word(r_score)} rainfall fit "
                     f"for FAO's range of {int(eco['ROPMN'])}-{int(eco['ROPMX'])} mm/year "
                     f"(this place averages {round(sum(rain12))} mm{'; irrigation can make up a shortfall' if r_score < 0.8 else ''}).")
        parts.append(f"<strong>Soil pH {ph}:</strong> {_fit_word(phs)} fit (FAO optimum {eco['PHOPMN']}-{eco['PHOPMX']}).")

        expected = None
        if season:
            try:
                w = typical_season_weather(lat, lon, season)
                y = predict_crop_yield(crop, 1.0, w['rain_mm'], w['temp_c'], w['humidity'], 120,
                                       lat=lat, lon=lon, season=season)
                if y['source'] == 'ai_model_district':
                    expected = {'season': season, 't_ha': y['yield_per_hectare'],
                                'low': y['range']['low'], 'high': y['range']['high']}
                    parts.append(f"<strong>Expected yield:</strong> about {y['yield_per_hectare']} t/ha "
                                 f"({y['range']['low']}-{y['range']['high']}) in the {season} season.")
            except Exception as e:
                print(f'Expected-yield lookup skipped for {crop}: {e}')

        picks.append({'crop': crop.capitalize(), 'confidence': round(score, 4), 'explanation': ' '.join(parts),
                      'location_likelihood': round(p, 4), 'ph_fit': round(phs, 2),
                      'climate_temp_fit': round(t_score, 2), 'climate_rain_fit': round(r_score, 2),
                      'expected_yield': expected, 'nearby_share_pct': round(share, 2)})

    others = []
    for crop in FRUIT_AND_OTHER_CROPS:
        t_score, r_score, _ = ecocrop_climate(crop, rain12, real_temp12)
        phs = ph_fit(crop, ph)
        phs = 1.0 if pd.isna(phs) else phs
        fit = min(t_score, r_score) * (1 - PH_WEIGHT + PH_WEIGHT * phs)
        if fit >= 0.5:
            others.append({'crop': crop.capitalize(), 'fit': round(fit, 2), 'temp_fit': _fit_word(t_score),
                           'rain_fit': _fit_word(r_score), 'ph_fit': _fit_word(phs)})
    others.sort(key=lambda o: -o['fit'])

    importance = {}
    for label, feats in FEATURE_GROUPS.items():
        importance[label] = round(sum(bundle['meta']['feature_importance'].get(f, 0.0) for f in feats), 4)

    climate = {'annual_rain_mm': round(sum(rain12)), 'temp_mean_c': round(float(np.mean(real_temp12)), 1),
               'coldest_month_c': round(float(np.min(real_temp12)), 1),
               'hottest_month_c': round(float(np.max(real_temp12)), 1)}
    return picks, others[:4], importance, near, climate


def nearest_district(lat, lon):
    """Closest district (by centroid) with its real crop shares, or None."""
    global _shares
    if _shares is None:
        coords = pd.read_csv(COORDS_PATH)
        coords = coords[coords['status'] == 'ok']
        _shares = (coords, pd.read_csv(SHARES_PATH))
    coords, shares = _shares
    d2 = (coords['lat'] - lat) ** 2 + ((coords['lon'] - lon) * np.cos(np.radians(lat))) ** 2
    best = coords.loc[d2.idxmin()]
    km = float(np.sqrt(d2.min()) * 111)
    sub = shares[(shares['state'] == best['state']) & (shares['district'] == best['district'])]
    return {'state': best['state'], 'district': best['district'].title(), 'km': round(km),
            'shares': dict(zip(sub['crop'], sub['share_pct']))}
