import os
import joblib
import numpy as np
from ml_models.crop_recommendation import CROP_IDEAL_CONDITIONS

# Mapping of fertilizers to their primary role and explanation templates
FERTILIZER_INFO = {
    'Urea': {
        'nutrient': 'Nitrogen (N)',
        'description': 'Urea is a highly concentrated nitrogenous fertilizer (46% N). Nitrogen is critical for vegetative growth, leaf development, and chlorophyll synthesis.',
        'reason': 'Recommended due to a significant Nitrogen deficit. It will help restore leaf color, boost photosynthesis, and accelerate vegetative growth.',
        'method': 'Soil broadcasting or foliar spray after irrigation.',
        'schedule': 'Split into two applications: 50% at sowing (basal) and 50% during active vegetative growth (30-45 days post-sowing).',
        'cost': '₹242 per 45 kg bag', 'price_per_kg': 242 / 45, 'price_source': 'Government-fixed MRP for neem-coated urea'
    },
    'DAP': {
        'nutrient': 'Phosphorus (P)',
        'description': 'Diammonium Phosphate (DAP) contains 18% Nitrogen and 46% Phosphorus. Phosphorus is essential for root development, flowering, and seed formation.',
        'reason': 'Recommended due to a Phosphorus deficit. It will promote strong root structures, speed up crop maturity, and enhance crop yield qualities.',
        'method': 'Basal application placed 2-3 inches below and to the side of the seed during sowing.',
        'schedule': 'Single full application at the time of sowing or transplanting.',
        'cost': '₹1,350 per 50 kg bag', 'price_per_kg': 27.00, 'price_source': 'Govt. of India average MRP, Aug 2024 (Lok Sabha reply, data.gov.in)'
    },
    'MOP': {
        'nutrient': 'Potassium (K)',
        'description': 'Muriate of Potash (MOP) contains 60% Potassium. Potassium regulates water balance, improves disease resistance, and aids enzyme activation.',
        'reason': 'Recommended due to a Potassium deficit. It will improve drought tolerance, strengthen crop stems, and protect crops from pests and diseases.',
        'method': 'Soil incorporation or broadcasting, preferably split-applied on light soils.',
        'schedule': 'Split into two applications: 50% as basal during sowing and 50% at the flowering stage.',
        'cost': '₹1,612 per 50 kg bag', 'price_per_kg': 32.25, 'price_source': 'Govt. of India average MRP, Aug 2024 (Lok Sabha reply, data.gov.in)'
    },
    '10-26-26': {
        'nutrient': 'Balanced NPK (Low N, High P & K)',
        'description': 'A complex NPK fertilizer with a ratio of 10:26:26. It is ideal for basal application in root-heavy or tuber crops.',
        'reason': 'Recommended for crops requiring low nitrogen but heavy phosphorus and potassium stimulation, aligning with your current soil profile.',
        'method': 'Band placement near the root zone or basal application.',
        'schedule': '100% applied during land preparation or sowing.',
        'cost': '₹1,485 per 50 kg bag', 'price_per_kg': 29.71, 'price_source': 'Govt. of India average MRP, Aug 2024 (Lok Sabha reply, data.gov.in)'
    },
    '14-35-14': {
        'nutrient': 'Balanced NPK (Medium N & K, Very High P)',
        'description': 'A complex fertilizer with a ratio of 14:35:14, particularly effective for seed-establishment and early crop growth stages.',
        'reason': 'Recommended because your soil has moderate nitrogen and potassium levels but requires a substantial phosphorus boost to establish roots and buds.',
        'method': 'Basal placement at the time of sowing.',
        'schedule': 'Single application during planting to support early seedling establishment.',
        'cost': '₹1,500 per 50 kg bag (approx.)', 'price_per_kg': 30.00, 'price_source': 'Approximate market price; this grade is not in the government MRP list'
    },
    '20-20-0': {
        'nutrient': 'Nitrogen-Phosphorus Complex (No K)',
        'description': 'Ammonium Phosphate Sulphate containing 20% Nitrogen and 20% Phosphorus, with zero potassium.',
        'reason': 'Recommended since your soil has healthy potassium reserves but requires balanced amounts of nitrogen and phosphorus.',
        'method': 'Broadcasting or deep band placement.',
        'schedule': 'Applied as a basal dose during planting or top-dressed within 20 days of crop emergence.',
        'cost': '₹1,271 per 50 kg bag', 'price_per_kg': 25.42, 'price_source': 'Govt. of India average MRP, Aug 2024 (Lok Sabha reply, data.gov.in) (grade 20-20-0-13)'
    },
    '28-28-0': {
        'nutrient': 'High Nitrogen-Phosphorus Complex',
        'description': 'Contains 28% Nitrogen and 28% Phosphorus. Suitable for cereal crops requiring high starting nitrogen and phosphorus.',
        'reason': 'Recommended to correct mild-to-moderate nitrogen and phosphorus deficiencies simultaneously while leveraging existing high potassium levels.',
        'method': 'Soil broadcasting followed by mixing, or banding.',
        'schedule': 'Split applied: 50% basal and 50% top-dressed at 30 days.',
        'cost': '₹1,550 per 50 kg bag (approx.)', 'price_per_kg': 31.00, 'price_source': 'Approximate market price; this grade is not in the government MRP list'
    },
    '17-17-17': {
        'nutrient': 'Fully Balanced NPK Complex',
        'description': 'A fully balanced complex fertilizer with equal parts Nitrogen, Phosphorus, and Potassium (17:17:17). Suits crops with roughly even nutrient demand across all three macronutrients.',
        'reason': 'Recommended because your soil shows a broadly even shortfall across Nitrogen, Phosphorus, and Potassium, rather than a deficiency concentrated in just one nutrient.',
        'method': 'Broadcasting or band placement near the root zone.',
        'schedule': 'Apply as a basal dose at sowing, with an optional smaller top-dress during active growth for long-duration crops.',
        'cost': '₹1,400 per 50 kg bag (approx.)', 'price_per_kg': 28.00, 'price_source': 'Approximate market price; this grade is not in the government MRP list'
    }
}

# Crops the trained ML model actually has real data for (from the Kaggle
# "Fertilizer Prediction" dataset). Every crop in the app's main 22-crop list
# is selectable on the Fertilizer page -- for a crop NOT in this list,
# predict_fertilizer() uses a transparent rule-based deficit calculation
# instead of routing it through the model (which would otherwise silently
# encode an unseen crop as an arbitrary *other* known one).
FERTILIZER_CROPS = [
    'Barley', 'Cotton', 'Ground Nuts', 'Maize', 'Millets', 'Oil seeds',
    'Paddy', 'Pulses', 'Sugarcane', 'Tobacco', 'Wheat'
]

# A couple of these have an equivalent name in CROP_IDEAL_CONDITIONS under a
# different spelling -- alias them so the NPK deficit comparison below can
# still run for those crops instead of falling back to the generic message.
_CROP_IDEAL_ALIASES = {
    'paddy': 'rice',
}

# The reverse direction: some of the app's main crop names have a real match
# in the Fertilizer dataset under a different spelling ('rice' is 'paddy'
# there; 'groundnut' is 'ground nuts'). Without this, those crops would
# wrongly fall back to the rule-based path despite real data existing.
_FERTILIZER_ML_ALIASES = {
    'rice': 'paddy',
    'groundnut': 'ground nuts',
}

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'fertilizer_model.joblib')
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'fertilizer_encoders.joblib')

SIGNIFICANT_SHORTFALL = 0.15  # 15% or more below the crop's ideal minimum counts as short
NUTRIENT_NAMES = {'N': 'nitrogen', 'P': 'phosphorus', 'K': 'potassium'}


def choose_fertilizer(rel):
    """Transparent soil-test rule. rel: {'N','P','K'} -> fraction below the crop's ideal
    minimum (0 if not short). Returns (fertilizer, companion or None, one-line reason)."""
    short = sorted((k for k, v in rel.items() if v >= SIGNIFICANT_SHORTFALL), key=lambda k: -rel[k])
    pct = {k: round(v * 100) for k, v in rel.items()}
    names = ' and '.join(NUTRIENT_NAMES[k] for k in short)
    if not short:
        return '17-17-17', None, ('No nutrient is significantly short, so only a light balanced maintenance dose '
                                  '(or farmyard manure) is needed.')
    if short == ['N']:
        return 'Urea', None, f'Only nitrogen is short ({pct["N"]}% below the ideal), so urea is the direct, cheapest fix.'
    if short == ['P']:
        return 'DAP', None, f'Only phosphorus is short ({pct["P"]}% below the ideal); DAP is the standard phosphorus source.'
    if short == ['K']:
        return 'MOP', None, f'Only potassium is short ({pct["K"]}% below the ideal); MOP (potash) is the direct fix.'
    if set(short) == {'N', 'P'}:
        pick = '28-28-0' if min(rel['N'], rel['P']) >= 0.4 else '20-20-0'
        return pick, None, f'Nitrogen and phosphorus are both short while potassium is fine, so an N-P complex fits.'
    if set(short) == {'P', 'K'}:
        return '10-26-26', None, f'Phosphorus and potassium are short but nitrogen is adequate, so a low-N, high-P and K complex fits.'
    if set(short) == {'N', 'K'}:
        return 'Urea', 'MOP', ('Nitrogen and potassium are short but phosphorus is fine. No common complex has just N and K, '
                               'so use urea plus MOP rather than paying for phosphorus you don\'t need.')
    if short[0] == 'P':
        return '14-35-14', None, f'All three are short, phosphorus most of all ({pct["P"]}% below), so a high-phosphorus complex fits.'
    return '17-17-17', None, f'All three nutrients are short ({names}), so a fully balanced complex fits.'


def predict_fertilizer(crop, soil_type, N, P, K):
    """
    Predict the optimal fertilizer and generate an explainable justification
    by comparing NPK deficits against the crop's ideal ranges.

    The fertilizer is chosen by choose_fertilizer(): a transparent rule on how far
    each nutrient is below this crop's ideal minimum ('source' = 'soil_test_rule';
    'no_crop_reference' when the crop has no reference range). The 99-record ML
    model only runs as a cross-check ('model_check'); it is too small to rely on.
    """
    crop_lower = crop.lower()
    soil_lower = soil_type.lower()

    # Determine the deficits/excesses -- needed either way (as the ML path's
    # explanation, or as the rule-based path's actual decision input)
    deficit_report = []
    n_def, p_def, k_def = 0.0, 0.0, 0.0
    ideal_lookup_crop = _CROP_IDEAL_ALIASES.get(crop_lower, crop_lower)
    has_ideals = ideal_lookup_crop in CROP_IDEAL_CONDITIONS
    if has_ideals:
        ideals = CROP_IDEAL_CONDITIONS[ideal_lookup_crop]

        # Nitrogen
        n_min, n_max = ideals['N']
        if N < n_min:
            n_def = n_min - N
            deficit_report.append(f"Nitrogen (N) is **deficient** by {n_def:.1f} mg/kg (Current: {N}, Ideal: {n_min}-{n_max})")
        elif N > n_max:
            deficit_report.append(f"Nitrogen (N) is **surplus** by {N - n_max:.1f} mg/kg (Current: {N}, Ideal: {n_min}-{n_max})")
        else:
            deficit_report.append(f"Nitrogen (N) is **optimal** (Current: {N}, Ideal: {n_min}-{n_max})")

        # Phosphorus
        p_min, p_max = ideals['P']
        if P < p_min:
            p_def = p_min - P
            deficit_report.append(f"Phosphorus (P) is **deficient** by {p_def:.1f} mg/kg (Current: {P}, Ideal: {p_min}-{p_max})")
        elif P > p_max:
            deficit_report.append(f"Phosphorus (P) is **surplus** by {P - p_max:.1f} mg/kg (Current: {P}, Ideal: {p_min}-{p_max})")
        else:
            deficit_report.append(f"Phosphorus (P) is **optimal** (Current: {P}, Ideal: {p_min}-{p_max})")

        # Potassium
        k_min, k_max = ideals['K']
        if K < k_min:
            k_def = k_min - K
            deficit_report.append(f"Potassium (K) is **deficient** by {k_def:.1f} mg/kg (Current: {K}, Ideal: {k_min}-{k_max})")
        elif K > k_max:
            deficit_report.append(f"Potassium (K) is **surplus** by {K - k_max:.1f} mg/kg (Current: {K}, Ideal: {k_min}-{k_max})")
        else:
            deficit_report.append(f"Potassium (K) is **optimal** (Current: {K}, Ideal: {k_min}-{k_max})")

    else:
        deficit_report.append("Detailed NPK ideal comparison is not available for this crop, but typical values are analyzed.")

    # The decision is the transparent soil-test rule. The 99-record model is only a
    # cross-check: it is too small to trust on its own (it suggested urea for soil with
    # almost no potash), so a disagreement is shown, never silently used.
    companion, rule_reason, model_pick = None, None, None
    if has_ideals:
        rel = {'N': n_def / n_min if n_min else 0.0, 'P': p_def / p_min if p_min else 0.0,
               'K': k_def / k_min if k_min else 0.0}
        fert_name, companion, rule_reason = choose_fertilizer(rel)
        source = 'soil_test_rule'
    else:
        fert_name, source = '17-17-17', 'no_crop_reference'
        rule_reason = ('There is no reference nutrient range for this crop yet, so only a balanced maintenance dose is '
                       'suggested. A soil test with crop-specific advice from your KVK is strongly recommended.')

    ml_crop_name = _FERTILIZER_ML_ALIASES.get(crop_lower, crop_lower)
    if ml_crop_name in [c.lower() for c in FERTILIZER_CROPS] and os.path.exists(MODEL_PATH) and os.path.exists(ENCODERS_PATH):
        model = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        crop_encoded = encoders['crop'].transform([ml_crop_name])[0]
        try:
            soil_encoded = encoders['soil'].transform([soil_lower])[0]
        except Exception:
            soil_encoded = encoders['soil'].transform([encoders['soil'].classes_[0]])[0]
        model_pick = str(model.predict(np.array([[soil_encoded, crop_encoded, N, P, K]]))[0])

    info = FERTILIZER_INFO.get(fert_name, {
        'nutrient': 'Balanced Nutrition',
        'description': 'A generic fertilizer formulation.',
        'reason': 'Selected by the ML model as the most optimal compound for your soil chemistry.',
        'method': 'Soil application near root zone.',
        'schedule': 'Apply as per crop growth cycle.',
        'cost': '₹1,000 - ₹1,500 per acre'
    })

    # Calculate recommended quantity based on deficits
    quantity_val = 50.0 # Default
    if fert_name == 'Urea' and n_def > 0:
        quantity_val = n_def * 1.8 + 35
    elif fert_name == 'DAP' and p_def > 0:
        quantity_val = p_def * 2.0 + 40
    elif fert_name == 'MOP' and k_def > 0:
        quantity_val = k_def * 1.5 + 25
    elif fert_name in ['10-26-26', '14-35-14', '20-20-0', '28-28-0', '17-17-17']:
        max_def = max(n_def, p_def, k_def)
        if max_def > 0:
            quantity_val = max_def * 1.6 + 40
        else:
            quantity_val = 50.0
            
    quantity_val = min(max(quantity_val, 30.0), 120.0) # Clamp between 30 and 120 kg
    quantity_str = f"{round(quantity_val, 1)} kg per acre"
    # The quantity rule above is a rough guide, not an agronomic dose equation (those need
    # state Soil Test Crop Response data, which is not openly published), so it is labelled as such.
    price_per_kg = info.get('price_per_kg')
    cost_for_quantity = (f"about ₹{round(quantity_val * price_per_kg):,} per acre for the suggested amount"
                         if price_per_kg else None)

    explanation = {
        'fertilizer': fert_name,
        'nutrient_focus': info['nutrient'],
        'description': info['description'],
        'reason': info['reason'],
        'deficits': deficit_report,
        'quantity': quantity_str,
        'method': info.get('method', 'Soil application near root zone.'),
        'schedule': info.get('schedule', 'Apply as per crop growth cycle.'),
        'cost_estimate': info.get('cost', '₹1,000 - ₹1,500 per acre'),
        'cost_for_quantity': cost_for_quantity,
        'price_source': info.get('price_source'),
        'quantity_note': 'Rough guide only. For the exact dose, use your Soil Health Card or ask your nearest Krishi Vigyan Kendra (KVK).',
        'rule_reason': rule_reason,
        'companion': companion,
        'companion_cost': FERTILIZER_INFO.get(companion, {}).get('cost') if companion else None,
        'model_check': None if model_pick is None else {'pick': model_pick, 'agrees': model_pick == fert_name},
        'source': source
    }

    return explanation
