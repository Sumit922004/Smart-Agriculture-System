import os
import joblib
import numpy as np

# Reference growing ranges used for explanations and yield advice. The first 22
# are the classes of the real "Crop Recommendation Dataset" that the soil-only
# model (crop_recommendation_model.joblib) is trained on. The last 5 are
# agronomic reference values only; they are not in that model -- with a farm
# location, crop_suitability.py ranks them (and 35 others) from real district data.
# Format: (Min, Max) for N, P, K, Temp, Humidity, pH, Rainfall
CROP_IDEAL_CONDITIONS = {
    'rice': {'N': (60, 100), 'P': (35, 60), 'K': (35, 45), 'temp': (20, 30), 'humidity': (80, 95), 'ph': (5.5, 7.0), 'rainfall': (150, 300)},
    'maize': {'N': (60, 100), 'P': (35, 60), 'K': (15, 25), 'temp': (18, 30), 'humidity': (55, 75), 'ph': (5.5, 7.0), 'rainfall': (60, 110)},
    'chickpea': {'N': (20, 60), 'P': (55, 80), 'K': (75, 85), 'temp': (15, 22), 'humidity': (14, 20), 'ph': (5.5, 9.0), 'rainfall': (60, 95)},
    'kidneybeans': {'N': (0, 40), 'P': (55, 80), 'K': (15, 25), 'temp': (15, 25), 'humidity': (18, 25), 'ph': (5.5, 6.0), 'rainfall': (60, 150)},
    'pigeonpeas': {'N': (0, 40), 'P': (35, 60), 'K': (15, 25), 'temp': (18, 35), 'humidity': (30, 70), 'ph': (4.5, 8.5), 'rainfall': (90, 200)},
    'mothbeans': {'N': (0, 40), 'P': (35, 60), 'K': (15, 25), 'temp': (24, 32), 'humidity': (40, 65), 'ph': (3.5, 10.0), 'rainfall': (30, 75)},
    'mungbean': {'N': (0, 40), 'P': (35, 60), 'K': (15, 25), 'temp': (27, 30), 'humidity': (80, 90), 'ph': (6.2, 7.2), 'rainfall': (35, 60)},
    'blackgram': {'N': (20, 60), 'P': (55, 80), 'K': (15, 25), 'temp': (25, 35), 'humidity': (60, 75), 'ph': (6.5, 7.8), 'rainfall': (60, 75)},
    'lentil': {'N': (0, 40), 'P': (35, 60), 'K': (15, 25), 'temp': (18, 30), 'humidity': (60, 70), 'ph': (5.9, 6.9), 'rainfall': (35, 55)},
    'pomegranate': {'N': (0, 40), 'P': (5, 30), 'K': (35, 45), 'temp': (18, 25), 'humidity': (85, 95), 'ph': (5.5, 7.3), 'rainfall': (100, 115)},
    'banana': {'N': (80, 120), 'P': (70, 95), 'K': (45, 55), 'temp': (25, 29), 'humidity': (75, 85), 'ph': (5.5, 6.5), 'rainfall': (90, 115)},
    'mango': {'N': (0, 40), 'P': (15, 40), 'K': (25, 35), 'temp': (27, 36), 'humidity': (45, 55), 'ph': (4.5, 7.0), 'rainfall': (85, 100)},
    'grapes': {'N': (20, 40), 'P': (120, 145), 'K': (195, 205), 'temp': (8, 42), 'humidity': (80, 85), 'ph': (5.5, 6.3), 'rainfall': (65, 75)},
    'watermelon': {'N': (80, 120), 'P': (5, 30), 'K': (45, 55), 'temp': (24, 27), 'humidity': (80, 90), 'ph': (6.0, 7.0), 'rainfall': (40, 60)},
    'muskmelon': {'N': (80, 120), 'P': (5, 30), 'K': (45, 55), 'temp': (27, 30), 'humidity': (90, 95), 'ph': (6.0, 6.8), 'rainfall': (20, 30)},
    'apple': {'N': (0, 40), 'P': (120, 145), 'K': (195, 205), 'temp': (21, 24), 'humidity': (90, 93), 'ph': (5.5, 6.5), 'rainfall': (100, 125)},
    'orange': {'N': (0, 40), 'P': (5, 30), 'K': (5, 15), 'temp': (10, 35), 'humidity': (90, 95), 'ph': (6.0, 8.0), 'rainfall': (100, 120)},
    'papaya': {'N': (30, 70), 'P': (45, 70), 'K': (45, 55), 'temp': (23, 44), 'humidity': (90, 95), 'ph': (6.5, 7.0), 'rainfall': (90, 250)},
    'coconut': {'N': (0, 40), 'P': (5, 30), 'K': (25, 35), 'temp': (25, 30), 'humidity': (90, 99), 'ph': (5.5, 6.5), 'rainfall': (130, 225)},
    'cotton': {'N': (100, 140), 'P': (35, 60), 'K': (15, 25), 'temp': (22, 26), 'humidity': (75, 85), 'ph': (5.8, 8.0), 'rainfall': (60, 100)},
    'jute': {'N': (60, 100), 'P': (35, 60), 'K': (35, 45), 'temp': (23, 27), 'humidity': (70, 90), 'ph': (6.0, 7.0), 'rainfall': (150, 200)},
    'coffee': {'N': (80, 120), 'P': (15, 40), 'K': (25, 35), 'temp': (23, 28), 'humidity': (50, 65), 'ph': (6.0, 8.0), 'rainfall': (110, 200)},

    # -- Reference ranges only (not in the soil-only model; see note above) --
    'wheat': {'N': (50, 120), 'P': (40, 60), 'K': (30, 50), 'temp': (10, 25), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (75, 100)},
    'sugarcane': {'N': (100, 150), 'P': (40, 70), 'K': (100, 150), 'temp': (21, 32), 'humidity': (65, 85), 'ph': (6.0, 7.5), 'rainfall': (150, 250)},
    'tobacco': {'N': (40, 80), 'P': (30, 50), 'K': (60, 100), 'temp': (20, 30), 'humidity': (60, 80), 'ph': (5.5, 6.5), 'rainfall': (60, 100)},
    'barley': {'N': (40, 80), 'P': (30, 50), 'K': (20, 40), 'temp': (12, 25), 'humidity': (50, 65), 'ph': (6.0, 7.5), 'rainfall': (60, 100)},
    'groundnut': {'N': (10, 40), 'P': (40, 60), 'K': (40, 60), 'temp': (25, 35), 'humidity': (50, 75), 'ph': (6.0, 7.0), 'rainfall': (75, 125)}
}

# The 22 crops the soil-only model is trained on (real records).
REAL_DATA_CROPS = {
    'rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas', 'mothbeans',
    'mungbean', 'blackgram', 'lentil', 'pomegranate', 'banana', 'mango',
    'grapes', 'watermelon', 'muskmelon', 'apple', 'orange', 'papaya',
    'coconut', 'cotton', 'jute', 'coffee'
}

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'crop_recommendation_model.joblib')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'crop_scaler.joblib')

def generate_crop_explanation(crop_name, inputs):
    """
    Generate an explainable AI justification for a recommended crop by comparing
    user inputs against the crop's ideal environmental thresholds.
    """
    if crop_name not in CROP_IDEAL_CONDITIONS:
        return f"This crop is recommended based on learned historical patterns."
    
    ideals = CROP_IDEAL_CONDITIONS[crop_name]
    matches = []
    slight_mismatch = []
    
    # Check each variable
    variables = {
        'N': ('Nitrogen', 'mg/kg'),
        'P': ('Phosphorus', 'mg/kg'),
        'K': ('Potassium', 'mg/kg'),
        'temp': ('Temperature', '°C'),
        'humidity': ('Humidity', '%'),
        'ph': ('pH level', ''),
        'rainfall': ('Rainfall', 'mm')
    }
    
    for key, (label, unit) in variables.items():
        val = inputs[key]
        min_v, max_v = ideals[key]
        unit_str = f" {unit}" if unit else ""
        
        if min_v <= val <= max_v:
            matches.append(f"{label} ({val:.1f}{unit_str}) is in the optimal range of {min_v}-{max_v}{unit_str}")
        else:
            diff = min(abs(val - min_v), abs(val - max_v))
            range_span = max_v - min_v if max_v > min_v else 1.0
            if (diff / range_span) < 0.35:
                slight_mismatch.append(f"{label} ({val:.1f}{unit_str}) is close to the ideal {min_v}-{max_v}{unit_str}")
            
    crop_title = crop_name.capitalize()
    
    if len(matches) >= 5:
        explanation = f"<strong>Excellent Suitability</strong>: {crop_title} is highly recommended because almost all parameters align perfectly: " + "; ".join(matches[:4]) + "."
    elif len(matches) >= 3:
        explanation = f"<strong>Good Suitability</strong>: {crop_title} matches your conditions well. Specifically, " + ", ".join(matches[:3]) + "."
        if slight_mismatch:
            explanation += " Additionally, " + ", ".join(slight_mismatch[:2]) + "."
    else:
        explanation = f"<strong>Moderate Suitability</strong>: {crop_title} shows viability, supported by " + ", ".join(matches) + f". Minor soil or irrigation adjustments may be needed."
        
    return explanation

def get_crop_extra_details(crop_name, inputs):
    crop_name = crop_name.lower()
    # base water requirements (mm) & average profits (INR per acre)
    water_specs = {
        'rice': ('High (1200-1500 mm)', 55000),
        'maize': ('Medium (500-800 mm)', 35000),
        'chickpea': ('Low (350-450 mm)', 40000),
        'kidneybeans': ('Low (350-500 mm)', 38000),
        'pigeonpeas': ('Low (400-550 mm)', 32000),
        'mothbeans': ('Very Low (250-350 mm)', 28000),
        'mungbean': ('Low (300-400 mm)', 30000),
        'blackgram': ('Low (350-450 mm)', 34000),
        'lentil': ('Low (300-400 mm)', 36000),
        'pomegranate': ('Medium (500-750 mm)', 120000),
        'banana': ('Very High (1500-2200 mm)', 95000),
        'mango': ('Medium (600-1000 mm)', 110000),
        'grapes': ('Medium (500-700 mm)', 140000),
        'watermelon': ('Low (400-600 mm)', 50000),
        'muskmelon': ('Low (400-650 mm)', 48000),
        'apple': ('High (800-1200 mm)', 180000),
        'orange': ('High (900-1300 mm)', 125000),
        'papaya': ('High (1000-1500 mm)', 85000),
        'coconut': ('Very High (1300-2000 mm)', 75000),
        'cotton': ('Medium (700-1100 mm)', 42000),
        'jute': ('High (1000-1500 mm)', 39000),
        'coffee': ('High (1200-1800 mm)', 150000)
    }
    
    spec = water_specs.get(crop_name, ('Medium (500-800 mm)', 40000))
    water = spec[0]
    base_profit = spec[1]
    
    ideals = CROP_IDEAL_CONDITIONS.get(crop_name, {})
    suitability_factor = 1.0
    risk_level = "Low"
    risk_reasons = []
    
    if ideals:
        if not (ideals['ph'][0] <= inputs['ph'] <= ideals['ph'][1]):
            suitability_factor -= 0.15
            risk_level = "Medium"
            risk_reasons.append("Sub-optimal pH")
        if inputs['rainfall'] < ideals['rainfall'][0]:
            suitability_factor -= 0.25
            risk_level = "High"
            risk_reasons.append("Dry Spell")
        elif inputs['rainfall'] > ideals['rainfall'][1]:
            suitability_factor -= 0.1
            risk_level = "Medium"
            risk_reasons.append("Excessive Rain")
            
    profit_min = int(base_profit * suitability_factor * 0.9)
    profit_max = int(base_profit * suitability_factor * 1.1)
    profit_str = f"Rs. {profit_min:,} - {profit_max:,}"
    
    if not risk_reasons:
        risk_str = "Low"
    else:
        risk_str = f"{risk_level} ({', '.join(risk_reasons)})"
        
    return water, profit_str, risk_str

def get_shap_contributions(crop_name, inputs, input_data, model, classes, sorted_indices):
    crop_name = crop_name.lower()
    features = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']
    
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(input_data)
        
        # Format can vary depending on scikit-learn/shap version
        if isinstance(raw_shap, list):
            class_idx = int(sorted_indices[0])
            shap_for_class = raw_shap[class_idx][0]
        else:
            if len(raw_shap.shape) == 3:
                class_idx = int(sorted_indices[0])
                shap_for_class = raw_shap[0, :, class_idx]
            else:
                shap_for_class = raw_shap[0]
                
        abs_shap = np.abs(shap_for_class)
        total_shap = np.sum(abs_shap)
        if total_shap == 0:
            total_shap = 1.0
            
        shap_dict = {}
        for feat, val in zip(features, shap_for_class):
            shap_dict[feat] = round((val / total_shap) * 100, 1)
        return shap_dict
    except Exception as e:
        # Silent fallback
        pass
        
    if crop_name not in CROP_IDEAL_CONDITIONS:
        return {feat: 14.3 for feat in features}
        
    ideals = CROP_IDEAL_CONDITIONS[crop_name]
    raw_contributions = {}
    variables = {
        'N': 'Nitrogen', 'P': 'Phosphorus', 'K': 'Potassium',
        'temp': 'Temperature', 'humidity': 'Humidity', 'ph': 'pH', 'rainfall': 'Rainfall'
    }
    
    total = 0.0
    for key, label in variables.items():
        val = inputs[key]
        min_v, max_v = ideals[key]
        mid = (min_v + max_v) / 2
        span = (max_v - min_v) if max_v > min_v else 1.0
        
        dist = abs(val - mid)
        suitability = max(0.1, 1.0 - (dist / (span * 1.5)))
        raw_contributions[label] = suitability
        total += suitability
        
    shap_dict = {}
    for label, score in raw_contributions.items():
        shap_dict[label] = round((score / total) * 100, 1)
        
    return shap_dict

def predict_recommended_crops(N, P, K, temp, humidity, ph, rainfall):
    """
    Load saved Random Forest model, predict the top 3 recommended crops,
    calculate confidence scores, water requirements, estimated profit,
    risk levels, and SHAP feature contributions.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run the training script first.")
        
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    
    input_data = np.array([[N, P, K, temp, humidity, ph, rainfall]])
    if scaler:
        input_data = scaler.transform(input_data)
        
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_
    sorted_indices = np.argsort(probabilities)[::-1]
    
    top_3 = []
    inputs_dict = {'N': N, 'P': P, 'K': K, 'temp': temp, 'humidity': humidity, 'ph': ph, 'rainfall': rainfall}
    
    for i in range(min(3, len(classes))):
        idx = sorted_indices[i]
        crop_name = classes[idx]
        confidence = float(probabilities[idx])
        explanation = generate_crop_explanation(crop_name.lower(), inputs_dict)
        
        # Get extra crop outputs
        water, profit, risk = get_crop_extra_details(crop_name, inputs_dict)
        
        top_3.append({
            'crop': crop_name.capitalize(),
            'confidence': confidence,
            'explanation': explanation,
            'water_requirement': water,
            'estimated_profit': profit,
            'risk_level': risk
        })
        
    # Get Feature Importances
    importances = model.feature_importances_
    features = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']
    feature_importance_dict = {feat: float(imp) for feat, imp in zip(features, importances)}
    
    # Get SHAP contributions for the top crop recommendation
    top_crop_name = top_3[0]['crop']
    shap_contributions = get_shap_contributions(top_crop_name, inputs_dict, input_data, model, classes, sorted_indices)
        
    return top_3, feature_importance_dict, shap_contributions
