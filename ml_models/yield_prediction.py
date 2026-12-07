import os
import json
import math
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'yield_model.joblib')
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'yield_encoders.joblib')
DISTRICT_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'district_yield_model.joblib')
DISTRICT_META_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'district_yield_meta.json')

_district_bundle = None


def _load_district_model():
    """The district model trained on real 1997-2015 district yields + weather
    (train_district_yield.py). Cached after first load; None if not trained."""
    global _district_bundle
    if _district_bundle is None and os.path.exists(DISTRICT_MODEL_PATH):
        bundle = joblib.load(DISTRICT_MODEL_PATH)
        with open(DISTRICT_META_PATH, encoding='utf-8') as f:
            bundle['meta'] = json.load(f)
        _district_bundle = bundle
    return _district_bundle


def district_model_crops():
    bundle = _load_district_model()
    return list(bundle['crops']) if bundle else []


def district_model_seasons():
    bundle = _load_district_model()
    return list(bundle['seasons']) if bundle else []


LOCAL_RECORD_RADIUS_KM = 100
_district_records = None


def _local_recorded_yield(crop_lower, lat, lon):
    """For crops too sparse to model (mango, orange, grapes): the yield actually recorded
    in the nearest district within LOCAL_RECORD_RADIUS_KM that grew it in 2+ years.
    Returns (median, p25, p75, district, km, n_records, first_year, last_year) or None."""
    global _district_records
    if _district_records is None:
        path = os.path.join(os.path.dirname(__file__), 'datasets', 'district_yield_data.csv')
        _district_records = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if _district_records.empty:
        return None
    g = _district_records[_district_records['crop'] == crop_lower]
    if g.empty:
        return None
    by = g.groupby(['state', 'district', 'lat', 'lon'])
    stats = by['yield_t_ha'].agg(['median', 'count', lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
    stats.columns = ['median', 'n', 'p25', 'p75']
    stats = stats.join(by['year'].agg(['min', 'max'])).reset_index()
    stats = stats[stats['n'] >= 2]
    if stats.empty:
        return None
    km = np.hypot(stats['lat'] - lat, (stats['lon'] - lon) * np.cos(np.radians(lat))) * 111
    best = stats.loc[km.idxmin()]
    if km.min() > LOCAL_RECORD_RADIUS_KM:
        return None
    return (float(best['median']), float(best['p25']), float(best['p75']), best['district'].title(),
            round(float(km.min())), int(best['n']), int(best['min']), int(best['max']))


def _predict_district(crop_lower, season, lat, lon, rainfall, temperature):
    bundle = _load_district_model()
    if not bundle or crop_lower not in bundle['crops'] or season not in bundle['seasons']:
        return None
    row = pd.DataFrame([{
        'crop_code': bundle['crops'].index(crop_lower), 'season_code': bundle['seasons'].index(season),
        'lat': lat, 'lon': lon, 'year': bundle['max_year'],
        'season_rain_mm': rainfall, 'season_temp_c': temperature}])[bundle['features']]
    per_ha = float(np.exp(bundle['model'].predict(row)[0]))
    err = bundle['meta']['per_crop'][crop_lower]['median_error_pct'] / 100.0
    return per_ha, err

# The model is trained on real FAOSTAT records, which only go up to this year
# for the crops available -- a tree model doesn't extrapolate trend features
# meaningfully past its training range, so inference intentionally holds
# "year" at the last real observed year rather than the current calendar
# year, to avoid a silent out-of-range guess.
INFERENCE_YEAR = 2018

# Typical reference yields (tons/hectare) for crops FAOSTAT's public India
# series doesn't cover at the crop level (see train_real_data.py). These are
# standard agronomic ballpark figures, not measured records -- used only as
# the anchor for the rule-based fallback below, modulated by how far the
# user's actual rainfall/temperature sit from the crop's ideal range.
REFERENCE_YIELD_T_HA = {
    'chickpea': 1.6, 'kidneybeans': 1.8, 'pigeonpeas': 1.2, 'mothbeans': 0.8,
    'mungbean': 0.9, 'blackgram': 1.0, 'pomegranate': 12.0, 'cotton': 2.8, 'jute': 3.2,
    # These 5 are used only if real FAOSTAT data for them didn't come through
    # in train_real_data.py -- wheat/barley/sugarcane/groundnut usually do
    # (see NEW_YIELD_CROPS there); tobacco has no real source and always
    # uses this reference value.
    'wheat': 3.5, 'sugarcane': 70.0, 'tobacco': 1.8, 'barley': 2.8, 'groundnut': 1.5
}


def _rule_based_yield(crop_lower, rainfall, temperature):
    """
    Fallback for crops with no real FAOSTAT yield record behind them: scales
    a reference yield by how close the given rainfall/temperature are to the
    crop's known ideal range (CROP_IDEAL_CONDITIONS) -- the same kind of
    Gaussian response-curve reasoning agronomic models use, just not fit to
    real per-record data for this specific crop.
    """
    from ml_models.crop_recommendation import CROP_IDEAL_CONDITIONS
    base_yield = REFERENCE_YIELD_T_HA.get(crop_lower, 3.0)

    if crop_lower in CROP_IDEAL_CONDITIONS:
        ideals = CROP_IDEAL_CONDITIONS[crop_lower]
        temp_opt = sum(ideals['temp']) / 2.0
        temp_factor = math.exp(-0.02 * ((temperature - temp_opt) ** 2))
        rain_opt = sum(ideals['rainfall']) / 2.0
        rain_ratio = rainfall / rain_opt if rain_opt else 1.0
        rain_factor = math.exp(-0.5 * ((rain_ratio - 1.0) ** 2))
    else:
        temp_factor, rain_factor = 0.85, 0.85  # unknown ideal range -- assume a modest penalty

    return max(0.1, base_yield * temp_factor * rain_factor)


def predict_crop_yield(crop, area, rainfall, temperature, humidity, fertilizer_usage,
                       lat=None, lon=None, season=None):
    """
    Predict yield per hectare, then scale by the user's area for total
    production. `rainfall` is the SEASON TOTAL in mm. Prediction paths, tracked
    in the returned 'source' field:
      - 'ai_model_district': a location + season were given and the crop is
        covered by the district model (train_district_yield.py) -- real
        district yields joined with real season weather.
      - 'ai_model': the older national FAOSTAT model (train_real_data.py),
        which was trained on annual rainfall, so it gets an annual equivalent.
      - 'rule_based': every other crop in the app's main list, via
        _rule_based_yield() above, rather than silently routing an unseen
        crop through the ML model (which would encode it as an arbitrary
        *other* known crop).

    `humidity` and `fertilizer_usage` are NOT fed into either path's yield
    number -- no real per-record data ties those to yield at this
    granularity. They still drive the suggestions/scoring below, which was
    always a separate rule-based layer.
    """
    from ml_models.data_prep.build_district_yield_data import SEASON_MONTHS
    crop_lower = crop.lower()
    typical_error = None
    season_months = len(SEASON_MONTHS.get(season, SEASON_MONTHS['Whole Year']))
    # The rule tables (CROP_IDEAL_CONDITIONS) are on a monthly-rainfall scale.
    monthly_rain = rainfall / season_months

    district = local = None
    if lat is not None and lon is not None and season:
        district = _predict_district(crop_lower, season, lat, lon, rainfall, temperature)
    if not district and lat is not None and lon is not None:
        local = _local_recorded_yield(crop_lower, lat, lon)

    local_record = None
    if district:
        predicted_yield_per_ha, typical_error = district
        source = 'ai_model_district'
    elif local:
        predicted_yield_per_ha = local[0]
        source = 'local_record'
        local_record = {'district': local[3], 'km': local[4], 'records': local[5],
                        'first_year': local[6], 'last_year': local[7]}
    elif not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODERS_PATH):
        predicted_yield_per_ha = _rule_based_yield(crop_lower, monthly_rain, temperature)
        source = 'rule_based'
    elif crop_lower in joblib.load(ENCODERS_PATH)['crop'].classes_:
        encoders = joblib.load(ENCODERS_PATH)
        model = joblib.load(MODEL_PATH)
        crop_encoded = encoders['crop'].transform([crop_lower])[0]
        # Input format: [Crop, Year, annual Rainfall, Temperature] -- matches training
        input_data = np.array([[crop_encoded, INFERENCE_YEAR, monthly_rain * 12, temperature]])
        predicted_yield_per_ha = max(0.01, float(model.predict(input_data)[0]))
        source = 'ai_model'
    else:
        predicted_yield_per_ha = _rule_based_yield(crop_lower, monthly_rain, temperature)
        source = 'rule_based'

    total_yield = predicted_yield_per_ha * area

    # Calculate yield potential score (0-100) and suggestions
    from ml_models.crop_recommendation import CROP_IDEAL_CONDITIONS
    
    temp_score = 100
    humidity_score = 100
    rain_score = 100
    fert_score = 100
    
    suggestions = []
    
    if crop_lower in CROP_IDEAL_CONDITIONS:
        ideals = CROP_IDEAL_CONDITIONS[crop_lower]
        
        # Temp check
        t_min, t_max = ideals['temp']
        if temperature < t_min:
            temp_score = max(50, 100 - (t_min - temperature) * 10)
            suggestions.append(f"Temperature is below ideal ({t_min}-{t_max}°C). Consider using crop row covers or plastic tunnels.")
        elif temperature > t_max:
            temp_score = max(50, 100 - (temperature - t_max) * 8)
            suggestions.append(f"Temperature is above ideal ({t_min}-{t_max}°C). Implement organic mulching to shield roots and conserve moisture.")
            
        # Humidity check
        h_min, h_max = ideals['humidity']
        if humidity < h_min:
            humidity_score = max(60, 100 - (h_min - humidity) * 2)
            suggestions.append(f"Low humidity levels ({humidity}% < {h_min}%). Utilize micro-sprinklers to create a cooler micro-climate.")
        elif humidity > h_max:
            humidity_score = max(60, 100 - (humidity - h_max) * 2)
            suggestions.append(f"High humidity levels ({humidity}% > {h_max}%). Space crops wider apart to prevent fungal outbreak and improve air circulation.")
            
        # Rainfall check
        r_min, r_max = ideals['rainfall']
        s_min, s_max = round(r_min * season_months), round(r_max * season_months)
        if monthly_rain < r_min:
            rain_score = max(40, 100 - (r_min - monthly_rain) * 0.8)
            suggestions.append(f"Season rainfall is deficient ({round(rainfall)} mm, ideal about {s_min}-{s_max} mm). Schedule supplementary drip irrigation sessions.")
        elif monthly_rain > r_max:
            rain_score = max(50, 100 - (monthly_rain - r_max) * 0.4)
            suggestions.append(f"Season rainfall is excessive ({round(rainfall)} mm, ideal about {s_min}-{s_max} mm). Ensure clean drainage channels to prevent waterlogging and root rot.")
            
    # Fertilizer check
    if fertilizer_usage < 80:
        fert_score = max(50, 100 - (80 - fertilizer_usage) * 1.5)
        suggestions.append(f"Low fertilizer dosage ({fertilizer_usage} kg/ha). Top-dress with nitrogenous fertilizers and organic compost to restore soil nutrients.")
    elif fertilizer_usage > 150:
        fert_score = max(60, 100 - (fertilizer_usage - 150) * 0.8)
        suggestions.append(f"Excessive fertilizer dosage ({fertilizer_usage} kg/ha). Restrict synthetic chemical inputs to avoid soil acidification and salt toxicity.")
        
    yield_potential_score = int(temp_score * 0.25 + humidity_score * 0.15 + rain_score * 0.35 + fert_score * 0.25)
    yield_potential_score = min(max(yield_potential_score, 35), 98)
    
    if not suggestions:
        suggestions.append("Environmental and nutrient conditions are optimal. Maintain standard cropping practices.")
    
    yield_range = None
    if typical_error is not None:
        low, high = predicted_yield_per_ha * (1 - typical_error), predicted_yield_per_ha * (1 + typical_error)
        yield_range = {'low': round(low, 2), 'high': round(high, 2), 'error_pct': round(typical_error * 100),
                       'total_low': round(low * area, 2), 'total_high': round(high * area, 2)}
    elif local:
        low, high = local[1], local[2]  # the middle half of the years actually recorded there
        yield_range = {'low': round(low, 2), 'high': round(high, 2), 'error_pct': None,
                       'total_low': round(low * area, 2), 'total_high': round(high * area, 2)}

    return {
        'yield_per_hectare': round(predicted_yield_per_ha, 2),
        'total_yield': round(total_yield, 2),
        'range': yield_range,
        'local_record': local_record,
        'season': season,
        'yield_potential_score': yield_potential_score,
        'suggestions': suggestions,
        'source': source,
        'inputs': {
            'crop': crop.capitalize(),
            'area': area,
            'rainfall': rainfall,
            'temp': temperature,
            'humidity': humidity,
            'fertilizer': fertilizer_usage
        }
    }
