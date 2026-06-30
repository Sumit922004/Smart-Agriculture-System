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
        'cost': '₹266.50 per 45 kg bag'
    },
    'DAP': {
        'nutrient': 'Phosphorus (P)',
        'description': 'Diammonium Phosphate (DAP) contains 18% Nitrogen and 46% Phosphorus. Phosphorus is essential for root development, flowering, and seed formation.',
        'reason': 'Recommended due to a Phosphorus deficit. It will promote strong root structures, speed up crop maturity, and enhance crop yield qualities.',
        'method': 'Basal application placed 2-3 inches below and to the side of the seed during sowing.',
        'schedule': 'Single full application at the time of sowing or transplanting.',
        'cost': '₹1,350.00 per 50 kg bag'
    },
    'MOP': {
        'nutrient': 'Potassium (K)',
        'description': 'Muriate of Potash (MOP) contains 60% Potassium. Potassium regulates water balance, improves disease resistance, and aids enzyme activation.',
        'reason': 'Recommended due to a Potassium deficit. It will improve drought tolerance, strengthen crop stems, and protect crops from pests and diseases.',
        'method': 'Soil incorporation or broadcasting, preferably split-applied on light soils.',
        'schedule': 'Split into two applications: 50% as basal during sowing and 50% at the flowering stage.',
        'cost': '₹1,700.00 per 50 kg bag'
    },
    '10-26-26': {
        'nutrient': 'Balanced NPK (Low N, High P & K)',
        'description': 'A complex NPK fertilizer with a ratio of 10:26:26. It is ideal for basal application in root-heavy or tuber crops.',
        'reason': 'Recommended for crops requiring low nitrogen but heavy phosphorus and potassium stimulation, aligning with your current soil profile.',
        'method': 'Band placement near the root zone or basal application.',
        'schedule': '100% applied during land preparation or sowing.',
        'cost': '₹1,470.00 per 50 kg bag'
    },
    '14-35-14': {
        'nutrient': 'Balanced NPK (Medium N & K, Very High P)',
        'description': 'A complex fertilizer with a ratio of 14:35:14, particularly effective for seed-establishment and early crop growth stages.',
        'reason': 'Recommended because your soil has moderate nitrogen and potassium levels but requires a substantial phosphorus boost to establish roots and buds.',
        'method': 'Basal placement at the time of sowing.',
        'schedule': 'Single application during planting to support early seedling establishment.',
        'cost': '₹1,500.00 per 50 kg bag'
    },
    '20-20-0': {
        'nutrient': 'Nitrogen-Phosphorus Complex (No K)',
        'description': 'Ammonium Phosphate Sulphate containing 20% Nitrogen and 20% Phosphorus, with zero potassium.',
        'reason': 'Recommended since your soil has healthy potassium reserves but requires balanced amounts of nitrogen and phosphorus.',
        'method': 'Broadcasting or deep band placement.',
        'schedule': 'Applied as a basal dose during planting or top-dressed within 20 days of crop emergence.',
        'cost': '₹1,250.00 per 50 kg bag'
    },
    '28-28-0': {
        'nutrient': 'High Nitrogen-Phosphorus Complex',
        'description': 'Contains 28% Nitrogen and 28% Phosphorus. Suitable for cereal crops requiring high starting nitrogen and phosphorus.',
        'reason': 'Recommended to correct mild-to-moderate nitrogen and phosphorus deficiencies simultaneously while leveraging existing high potassium levels.',
        'method': 'Soil broadcasting followed by mixing, or banding.',
        'schedule': 'Split applied: 50% basal and 50% top-dressed at 30 days.',
        'cost': '₹1,550.00 per 50 kg bag'
    }
}

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'fertilizer_model.joblib')
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'fertilizer_encoders.joblib')

def predict_fertilizer(crop, soil_type, N, P, K):
    """
    Load saved model and encoders, predict optimal fertilizer,
    and generate explainable AI justification by comparing NPK deficits.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODERS_PATH):
        raise FileNotFoundError("Fertilizer model or encoder files not found. Please train models first.")
        
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    
    crop_lower = crop.lower()
    soil_lower = soil_type.lower()
    
    # Encode categorical variables safely
    try:
        crop_encoded = encoders['crop'].transform([crop_lower])[0]
    except Exception:
        # Fallback to the first crop if unseen
        crop_encoded = encoders['crop'].transform([encoders['crop'].classes_[0]])[0]
        
    try:
        soil_encoded = encoders['soil'].transform([soil_lower])[0]
    except Exception:
        soil_encoded = encoders['soil'].transform([encoders['soil'].classes_[0]])[0]
        
    # Predict
    input_data = np.array([[soil_encoded, crop_encoded, N, P, K]])
    prediction = model.predict(input_data)[0]
    
    # Get explanation details
    fert_name = str(prediction)
    info = FERTILIZER_INFO.get(fert_name, {
        'nutrient': 'Balanced Nutrition',
        'description': 'A generic fertilizer formulation.',
        'reason': 'Selected by the ML model as the most optimal compound for your soil chemistry.',
        'method': 'Soil application near root zone.',
        'schedule': 'Apply as per crop growth cycle.',
        'cost': '₹1,000 - ₹1,500 per acre'
    })
    
    # Determine the deficits/excesses
    deficit_report = []
    n_def, p_def, k_def = 0.0, 0.0, 0.0
    if crop_lower in CROP_IDEAL_CONDITIONS:
        ideals = CROP_IDEAL_CONDITIONS[crop_lower]
        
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
        
    # Calculate recommended quantity based on deficits
    quantity_val = 50.0 # Default
    if fert_name == 'Urea' and n_def > 0:
        quantity_val = n_def * 1.8 + 35
    elif fert_name == 'DAP' and p_def > 0:
        quantity_val = p_def * 2.0 + 40
    elif fert_name == 'MOP' and k_def > 0:
        quantity_val = k_def * 1.5 + 25
    elif fert_name in ['10-26-26', '14-35-14', '20-20-0', '28-28-0']:
        max_def = max(n_def, p_def, k_def)
        if max_def > 0:
            quantity_val = max_def * 1.6 + 40
        else:
            quantity_val = 50.0
            
    quantity_val = min(max(quantity_val, 30.0), 120.0) # Clamp between 30 and 120 kg
    quantity_str = f"{round(quantity_val, 1)} kg per acre"

    explanation = {
        'fertilizer': fert_name,
        'nutrient_focus': info['nutrient'],
        'description': info['description'],
        'reason': info['reason'],
        'deficits': deficit_report,
        'quantity': quantity_str,
        'method': info.get('method', 'Soil application near root zone.'),
        'schedule': info.get('schedule', 'Apply as per crop growth cycle.'),
        'cost_estimate': info.get('cost', '₹1,000 - ₹1,500 per acre')
    }
    
    return explanation
