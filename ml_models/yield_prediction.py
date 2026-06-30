import os
import joblib
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'yield_model.joblib')
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'yield_encoders.joblib')

def predict_crop_yield(crop, area, rainfall, temperature, humidity, fertilizer_usage):
    """
    Load saved XGBoost Yield model and encoders, predict yield,
    and calculate total production (tons/hectare * area).
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODERS_PATH):
        raise FileNotFoundError("Yield model or encoders not found. Please train models first.")
        
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    
    crop_lower = crop.lower()
    
    try:
        crop_encoded = encoders['crop'].transform([crop_lower])[0]
    except Exception:
        # Fallback to the first crop if unseen
        crop_encoded = encoders['crop'].transform([encoders['crop'].classes_[0]])[0]
        
    # Input format: [Crop, Area, Rainfall, Temperature, Humidity, Fertilizer_Usage]
    input_data = np.array([[crop_encoded, area, rainfall, temperature, humidity, fertilizer_usage]])
    
    # Predict yield per hectare
    predicted_yield_per_ha = float(model.predict(input_data)[0])
    
    # Ensure yield cannot be negative
    predicted_yield_per_ha = max(0.01, predicted_yield_per_ha)
    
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
        if rainfall < r_min:
            rain_score = max(40, 100 - (r_min - rainfall) * 0.8)
            suggestions.append(f"Rainfall is deficient ({rainfall}mm < {r_min}mm). Schedule supplementary drip irrigation sessions.")
        elif rainfall > r_max:
            rain_score = max(50, 100 - (rainfall - r_max) * 0.4)
            suggestions.append(f"Rainfall is excessive ({rainfall}mm > {r_max}mm). Ensure clean drainage channels to prevent waterlogging and root rot.")
            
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
    
    return {
        'yield_per_hectare': round(predicted_yield_per_ha, 2),
        'total_yield': round(total_yield, 2),
        'yield_potential_score': yield_potential_score,
        'suggestions': suggestions,
        'inputs': {
            'crop': crop.capitalize(),
            'area': area,
            'rainfall': rainfall,
            'temp': temperature,
            'humidity': humidity,
            'fertilizer': fertilizer_usage
        }
    }
