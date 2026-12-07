import os
import joblib
import numpy as np
from datetime import datetime, timedelta

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'price_model.joblib')
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), 'saved_models', 'price_encoders.joblib')

# Base market price benchmarks per quintal (100 kg) in INR for reference/scaling
CROP_BASE_PRICES = {
    'rice': 2200,
    'maize': 1900,
    'chickpea': 5300,
    'kidneybeans': 6500,
    'pigeonpeas': 7000,
    'mothbeans': 6000,
    'mungbean': 7200,
    'blackgram': 6600,
    'lentil': 6200,
    'pomegranate': 8000,
    'banana': 1800,
    'mango': 5000,
    'grapes': 7000,
    'watermelon': 1200,
    'muskmelon': 1500,
    'apple': 9000,
    'orange': 4000,
    'papaya': 2500,
    'coconut': 3000,
    'cotton': 6800,
    'jute': 4500,
    'coffee': 15000,
    # Added crops -- reference prices approximate recent Indian market/MSP
    # levels (sugarcane is priced per quintal of cane, not per quintal of a
    # processed product, hence the much lower figure than grain crops).
    'wheat': 2300,
    'sugarcane': 340,
    'tobacco': 18000,
    'barley': 1900,
    'groundnut': 5800
}

def predict_price(crop, month, year):
    """
    Load saved XGBoost Price model and encoders, predict future price
    per quintal for a specific crop, month, and year.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODERS_PATH):
        raise FileNotFoundError("Price model or encoders not found. Please train models first.")
        
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    
    crop_lower = crop.lower()
    
    try:
        crop_encoded = encoders['crop'].transform([crop_lower])[0]
    except Exception:
        # Fallback to the first crop if unseen
        crop_encoded = encoders['crop'].transform([encoders['crop'].classes_[0]])[0]
        
    input_data = np.array([[crop_encoded, month, year]])
    predicted_price = float(model.predict(input_data)[0])
    
    # Bound predicted price to realistic values
    base_price = CROP_BASE_PRICES.get(crop_lower, 3000)
    min_price = base_price * 0.7
    max_price = base_price * 1.6
    
    predicted_price = max(min_price, min(predicted_price, max_price))
    
    return round(predicted_price, 2)

def get_crop_price_trends(crop):
    """
    Generate historical prices (last 6 months) and forecast prices (next 6 months)
    for rendering in Chart.js.
    """
    crop_lower = crop.lower()
    current_date = datetime.now()
    
    history_labels = []
    history_values = []
    
    forecast_labels = []
    forecast_values = []
    
    # 1. Historical data (simulated/modeled backwards)
    for i in range(6, 0, -1):
        past_date = current_date - timedelta(days=i*30)
        p_month = past_date.month
        p_year = past_date.year
        
        # We can predict using model
        try:
            val = predict_price(crop_lower, p_month, p_year)
        except Exception:
            # Fallback if models are not trained yet
            val = CROP_BASE_PRICES.get(crop_lower, 3000) * (1.0 + np.sin(p_month) * 0.08)
            
        history_labels.append(past_date.strftime("%b %Y"))
        history_values.append(round(val, 2))
        
    # 2. Forecasted data (next 6 months)
    for i in range(6):
        future_date = current_date + timedelta(days=i*30)
        f_month = future_date.month
        f_year = future_date.year
        
        try:
            val = predict_price(crop_lower, f_month, f_year)
        except Exception:
            val = CROP_BASE_PRICES.get(crop_lower, 3000) * (1.0 + np.sin(f_month) * 0.08)
            
        forecast_labels.append(future_date.strftime("%b %Y"))
        forecast_values.append(round(val, 2))
        
    return {
        'crop': crop.capitalize(),
        'history_labels': history_labels,
        'history_values': history_values,
        'forecast_labels': forecast_labels,
        'forecast_values': forecast_values,
        'current_price': forecast_values[0]
    }
