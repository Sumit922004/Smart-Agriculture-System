import os
import re
import json
from io import BytesIO
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_file, flash
import requests

from config import Config
import db_manager

# ML prediction imports
from ml_models.crop_recommendation import predict_recommended_crops
from ml_models.fertilizer_rec import predict_fertilizer
from ml_models.yield_prediction import predict_crop_yield
from ml_models.price_prediction import predict_price, get_crop_price_trends, CROP_BASE_PRICES, get_price_forecast_details
from ml_models.disease_prediction import predict_leaf_disease
from ai_assistant import get_chatbot_response, translate_text

# Reportlab PDF generator imports
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

app = Flask(__name__)
app.config.from_object(Config)
Config.init_app(app)

# Initialize database
db_manager.init_db()

# ==========================================
# AUTHENTICATION DECORATORS
# ==========================================

def login_required(f):
    """Decorator to protect routes requiring user login."""
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.context_processor
def inject_user():
    """Inject current username into all templates if logged in."""
    return dict(current_user=session.get('username'))


# ==========================================
# AUTHENTICATION ROUTES
# ==========================================

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash("Passwords do not match!", "danger")
            return render_template('register.html')
            
        user_id = db_manager.register_user(username, email, password)
        if user_id:
            flash("Registration successful! Please log in.", "success")
            return redirect(url_for('login'))
        else:
            flash("Username or Email already exists.", "danger")
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username_or_email = request.form['username_or_email']
        password = request.form['password']
        
        user = db_manager.authenticate_user(username_or_email, password)
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['email'] = user['email']
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid credentials. Please try again.", "danger")
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for('login'))


# ==========================================
# MAIN INTERFACE & MODULE ROUTES
# ==========================================

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session['user_id']
    history = db_manager.get_user_history(user_id, limit=6)
    stats = db_manager.get_dashboard_statistics(user_id)
    
    # Try to find the latest Crop Recommendation inputs from history to make dashboard fully dynamic
    n, p, k, ph, temp, humidity, rainfall = 80.0, 45.0, 40.0, 6.3, 24.5, 75.0, 120.0 # defaults
    
    latest_pred = db_manager.get_latest_crop_prediction(user_id)
    if latest_pred and latest_pred.get('inputs'):
        inputs = latest_pred['inputs']
        n = inputs.get('N', n)
        p = inputs.get('P', p)
        k = inputs.get('K', k)
        ph = inputs.get('ph', ph)
        temp = inputs.get('temp', temp)
        humidity = inputs.get('humidity', humidity)
        rainfall = inputs.get('rainfall', rainfall)
        
    health_score = calculate_farm_health_score(n, p, k, ph, temp, humidity, rainfall)
    risks = predict_farm_risks(n, p, k, ph, temp, humidity, rainfall)
    
    lang = session.get('lang', 'en')
    alerts = generate_smart_alerts(n, p, k, ph, temp, humidity, rainfall, lang)
    
    # Translate risks if not English
    if lang != 'en':
        for key in risks:
            risks[key]['level'] = translate_text(risks[key]['level'], lang)
            risks[key]['mitigation'] = translate_text(risks[key]['mitigation'], lang)
            
    # Get weather simulation defaults for quick dashboard preview
    default_weather = get_weather_data("Delhi") # Default location
    
    return render_template(
        'dashboard.html', 
        history=history, 
        stats=stats,
        weather=default_weather,
        health_score=health_score,
        risks=risks,
        alerts=alerts,
        active_lang=lang
    )

@app.route('/crop-recommendation', methods=['GET', 'POST'])
@login_required
def crop_recommendation():
    result = None
    feature_importance = None
    inputs = None
    
    if request.method == 'POST':
        try:
            n = float(request.form['nitrogen'])
            p = float(request.form['phosphorus'])
            k = float(request.form['potassium'])
            temp = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])
            
            lat = request.form.get('latitude')
            lng = request.form.get('longitude')
            lat = float(lat) if lat else None
            lng = float(lng) if lng else None
            
            inputs = {
                'N': n, 'P': p, 'K': k, 'temp': temp, 'humidity': humidity, 'ph': ph, 'rainfall': rainfall,
                'latitude': lat, 'longitude': lng
            }
            
            # Predict
            top_3, feature_importance, shap_contributions = predict_recommended_crops(n, p, k, temp, humidity, ph, rainfall)
            result = top_3
            
            # Log to history
            db_manager.add_prediction(
                session['user_id'], 
                'Crop Recommendation', 
                inputs, 
                {
                    'recommendations': top_3, 
                    'feature_importance': feature_importance,
                    'shap_contributions': shap_contributions
                },
                latitude=lat,
                longitude=lng
            )
            
            flash("Crop recommendation computed successfully!", "success")
        except Exception as e:
            flash(f"Error computing crop recommendation: {str(e)}", "danger")
            
    return render_template(
        'crop.html', 
        result=result, 
        feature_importance=feature_importance, 
        shap_contributions=shap_contributions if 'shap_contributions' in locals() else None,
        inputs=inputs
    )

@app.route('/fertilizer-recommendation', methods=['GET', 'POST'])
@login_required
def fertilizer_recommendation():
    result = None
    inputs = None
    
    if request.method == 'POST':
        try:
            crop = request.form['crop']
            soil = request.form['soil_type']
            n = float(request.form['nitrogen'])
            p = float(request.form['phosphorus'])
            k = float(request.form['potassium'])
            
            inputs = {'crop': crop, 'soil_type': soil, 'N': n, 'P': p, 'K': k}
            
            # Predict
            result = predict_fertilizer(crop, soil, n, p, k)
            
            lang = session.get('lang', 'en')
            if lang != 'en':
                result['fertilizer'] = translate_text(result['fertilizer'], lang)
                result['nutrient_focus'] = translate_text(result['nutrient_focus'], lang)
                result['description'] = translate_text(result['description'], lang)
                result['reason'] = translate_text(result['reason'], lang)
                result['quantity'] = translate_text(result['quantity'], lang)
                result['method'] = translate_text(result['method'], lang)
                result['schedule'] = translate_text(result['schedule'], lang)
                result['cost_estimate'] = translate_text(result['cost_estimate'], lang)
                result['deficits'] = [translate_text(d, lang) for d in result['deficits']]
                
            # Log to history
            db_manager.add_prediction(
                session['user_id'],
                'Fertilizer Recommendation',
                inputs,
                result
            )
            flash("Fertilizer recommendation computed successfully!", "success")
        except Exception as e:
            flash(f"Error computing fertilizer recommendation: {str(e)}", "danger")
            
    # List of supported crops
    supported_crops = sorted(list(CROP_BASE_PRICES.keys()))
    return render_template('fertilizer.html', result=result, inputs=inputs, crops=supported_crops)

@app.route('/disease-prediction', methods=['GET', 'POST'])
@login_required
def disease_prediction():
    result = None
    filename = None
    
    if request.method == 'POST':
        if 'leaf_image' not in request.files:
            flash("No file part uploaded.", "danger")
            return redirect(request.url)
            
        file = request.files['leaf_image']
        if file.filename == '':
            flash("No image selected.", "danger")
            return redirect(request.url)
            
        if file:
            try:
                # Save uploaded image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                secure_name = f"user_{session['user_id']}_{timestamp}_{file.filename}"
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_name)
                file.save(file_path)
                
                # Predict disease
                result = predict_leaf_disease(file_path)
                filename = secure_name
                
                lang = session.get('lang', 'en')
                if lang != 'en':
                    result['disease'] = translate_text(result['disease'], lang)
                    result['status'] = translate_text(result['status'], lang)
                    result['organic_treatment'] = translate_text(result['organic_treatment'], lang)
                    result['chemical_treatment'] = translate_text(result['chemical_treatment'], lang)
                    result['symptoms'] = [translate_text(s, lang) for s in result['symptoms']]
                    result['prevention'] = [translate_text(p, lang) for p in result['prevention']]
                
                # Extract coordinates
                lat = request.form.get('latitude')
                lng = request.form.get('longitude')
                lat = float(lat) if lat else None
                lng = float(lng) if lng else None
                
                # Log to history (store relative file path for rendering)
                inputs = {'image_file': secure_name, 'latitude': lat, 'longitude': lng}
                db_manager.add_prediction(
                    session['user_id'],
                    'Disease Prediction',
                    inputs,
                    result,
                    latitude=lat,
                    longitude=lng
                )
                flash("Image classification complete!", "success")
            except Exception as e:
                flash(f"Error classifying plant leaf image: {str(e)}", "danger")
                
    return render_template('disease.html', result=result, filename=filename)

@app.route('/yield-prediction', methods=['GET', 'POST'])
@login_required
def yield_prediction():
    result = None
    inputs = None
    
    if request.method == 'POST':
        try:
            crop = request.form['crop']
            area = float(request.form['area'])
            rainfall = float(request.form['rainfall'])
            temp = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            fertilizer = float(request.form['fertilizer'])
            
            inputs = {
                'crop': crop,
                'area': area,
                'rainfall': rainfall,
                'temperature': temp,
                'humidity': humidity,
                'fertilizer': fertilizer
            }
            
            # Predict
            result = predict_crop_yield(crop, area, rainfall, temp, humidity, fertilizer)
            
            lang = session.get('lang', 'en')
            if lang != 'en':
                result['suggestions'] = [translate_text(sug, lang) for sug in result['suggestions']]
                result['inputs']['crop'] = translate_text(result['inputs']['crop'], lang)
                
            # Log
            db_manager.add_prediction(
                session['user_id'],
                'Yield Prediction',
                inputs,
                result
            )
            flash("Yield prediction calculated successfully!", "success")
        except Exception as e:
            flash(f"Error predicting yield: {str(e)}", "danger")
            
    supported_crops = sorted(list(CROP_BASE_PRICES.keys()))
    return render_template('yield.html', result=result, inputs=inputs, crops=supported_crops)

@app.route('/price-prediction', methods=['GET', 'POST'])
@login_required
def price_prediction():
    result = None
    inputs = None
    chart_data = None
    
    if request.method == 'POST':
        try:
            crop = request.form['crop']
            month = int(request.form['month'])
            year = int(request.form['year'])
            fuel_price = float(request.form.get('fuel_price', 95.0))
            mileage = float(request.form.get('mileage', 4.0))
            quantity = float(request.form.get('quantity', 50.0))
            
            inputs = {
                'crop': crop, 
                'month': month, 
                'year': year, 
                'fuel_price': fuel_price, 
                'mileage': mileage, 
                'quantity': quantity
            }
            
            # Predict
            predicted_price = predict_price(crop, month, year)
            chart_data = get_crop_price_trends(crop)
            
            # Calculate arbitrage
            mandis = [
                {'name': 'Local APMC Mandi', 'distance': 15, 'premium': 1.00},
                {'name': 'Regional Hub Mandi', 'distance': 60, 'premium': 1.04},
                {'name': 'State Terminal Market', 'distance': 140, 'premium': 1.09}
            ]
            arbitrage = []
            for mandi in mandis:
                mandi_price = round(predicted_price * mandi['premium'], 2)
                fuel_cost = round(((mandi['distance'] * 2) / mileage) * fuel_price, 2)
                gross_revenue = round(mandi_price * quantity, 2)
                net_profit = round(gross_revenue - fuel_cost, 2)
                net_price_per_q = round(net_profit / quantity, 2)
                arbitrage.append({
                    'name': mandi['name'],
                    'distance': mandi['distance'],
                    'price': mandi_price,
                    'fuel_cost': fuel_cost,
                    'gross_revenue': gross_revenue,
                    'net_profit': net_profit,
                    'net_price_per_q': net_price_per_q
                })
            
            forecast_details = get_price_forecast_details(crop, predicted_price)
            
            result = {
                'predicted_price': predicted_price,
                'crop_title': crop.capitalize(),
                'month_name': datetime(2000, month, 1).strftime('%B'),
                'year': year,
                'arbitrage': arbitrage,
                **forecast_details
            }
            
            # Log
            db_manager.add_prediction(
                session['user_id'],
                'Price Prediction',
                inputs,
                {**result, **chart_data}
            )
            flash("Price forecast complete!", "success")
        except Exception as e:
            flash(f"Error forecasting prices: {str(e)}", "danger")
            
    supported_crops = sorted(list(CROP_BASE_PRICES.keys()))
    return render_template('price.html', result=result, inputs=inputs, crops=supported_crops, chart_data=chart_data)

@app.route('/weather', methods=['GET', 'POST'])
@login_required
def weather_analysis():
    location = "Delhi"
    if request.method == 'POST':
        location = request.form.get('location', 'Delhi')
        
    weather = get_weather_data(location)
    return render_template('weather.html', weather=weather, location=location)

@app.route('/chatbot')
@login_required
def chatbot():
    return render_template('chatbot.html')

@app.route('/history')
@login_required
def history():
    user_id = session['user_id']
    logs = db_manager.get_user_history(user_id)
    return render_template('history.html', logs=logs)

# ==========================================
# REST API CHATBOT ENDPOINT
# ==========================================

@app.route('/api/chatbot', methods=['POST'])
@login_required
def api_chatbot():
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({'response': 'Invalid request parameters.'}), 400
        
    response = get_chatbot_response(data['message'])
    return jsonify({'response': response})

@app.route('/api/price-trends/<crop>')
@login_required
def api_price_trends(crop):
    try:
        trends = get_crop_price_trends(crop)
        return jsonify(trends)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==========================================
# ADVANCED SYSTEM APIS & PUBLIC VERIFICATION
# ==========================================

@app.route('/api/soil-grids')
@login_required
def api_soil_grids():
    lat = request.args.get('lat', type=float)
    lng = request.args.get('lng', type=float)
    if lat is None or lng is None:
        return jsonify({'error': 'Missing lat/lng parameters'}), 400
    
    import hashlib
    loc_str = f"{round(lat, 2)},{round(lng, 2)}"
    h = int(hashlib.md5(loc_str.encode()).hexdigest(), 16)
    
    n = 20 + (h % 100)           # 20 to 120
    p = 15 + ((h // 10) % 80)    # 15 to 95
    k = 10 + ((h // 100) % 150)  # 10 to 160
    ph = round(5.5 + ((h // 1000) % 30) * 0.1, 1) # 5.5 to 8.5
    temp = round(15.0 + ((h // 10000) % 250) * 0.1, 1) # 15.0 to 40.0
    humidity = 30 + ((h // 100000) % 60) # 30 to 90
    rainfall = round(30.0 + ((h // 1000000) % 2500) * 0.1, 1) # 30 to 280
    
    return jsonify({
        'nitrogen': n,
        'phosphorus': p,
        'potassium': k,
        'ph': ph,
        'temperature': temp,
        'humidity': humidity,
        'rainfall': rainfall
    })

@app.route('/api/disease-heatmap')
@login_required
def api_disease_heatmap():
    try:
        outbreaks = db_manager.get_disease_outbreaks()
        return jsonify(outbreaks)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/verify/<uuid>')
def verify_report(uuid):
    pred = db_manager.get_prediction_by_uuid(uuid)
    if not pred:
        return render_template('verify.html', error="Invalid verification code or report does not exist.")
    return render_template('verify.html', pred=pred)


# ==========================================
# LANGUAGE & AUDIO VOICE ROUTING
# ==========================================

@app.route('/change-language/<lang>')
def change_language(lang):
    if lang in ['en', 'hi', 'kn', 'mr']:
        session['lang'] = lang
    return redirect(request.referrer or url_for('dashboard'))

@app.route('/api/speak')
def api_speak():
    text = request.args.get('text', '')
    lang = request.args.get('lang', 'en')
    if not text:
        return "Missing text parameter", 400
        
    try:
        from gtts import gTTS
        from io import BytesIO
        
        # Remove markdown/formatting characters
        clean_text = re.sub(r'[\*#_`\-]', '', text)
        clean_text = clean_text.replace('\n', ' ')
        
        tts = gTTS(text=clean_text, lang=lang, slow=False)
        fp = BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return send_file(fp, mimetype='audio/mp3')
    except Exception as e:
        print(f"TTS Error: {e}")
        return f"TTS generation failed: {str(e)}", 500

# ==========================================
# ADVANCED PLATFORM DECISION ENGINES
# ==========================================

def calculate_farm_health_score(n, p, k, ph, temp, humidity, rainfall):
    # Soil health component (30 points)
    ph_score = 10 if (6.0 <= ph <= 7.0) else max(2, 10 - abs(ph - 6.5) * 4)
    n_score = 10 if (50 <= n <= 100) else max(2, 10 - abs(n - 75) * 0.15)
    p_score = 5 if (30 <= p <= 70) else max(1, 5 - abs(p - 50) * 0.1)
    k_score = 5 if (30 <= k <= 70) else max(1, 5 - abs(k - 50) * 0.1)
    soil_score = ph_score + n_score + p_score + k_score
    
    # Weather suitability (40 points)
    temp_score = 15 if (20 <= temp <= 30) else max(3, 15 - abs(temp - 25) * 0.8)
    hum_score = 10 if (50 <= humidity <= 80) else max(2, 10 - abs(humidity - 65) * 0.3)
    rain_score = 15 if (100 <= rainfall <= 200) else max(3, 15 - abs(rainfall - 150) * 0.08)
    weather_score = temp_score + hum_score + rain_score
    
    # Outbreak/Risk penalty (30 points)
    penalty = 0.0
    if temp > 35 or temp < 10:
        penalty += 8
    if humidity > 85 and temp > 28: # High fungal disease risk
        penalty += 12
    if rainfall < 40 or rainfall > 350:
        penalty += 10
        
    risk_penalty_score = max(5, 30 - penalty)
    
    health_score = int(soil_score + weather_score + risk_penalty_score)
    return min(max(health_score, 10), 100)

def predict_farm_risks(n, p, k, ph, temp, humidity, rainfall):
    # Weather Risk
    weather_risk = "Low"
    weather_mitigation = "Weather parameters are within historically stable ranges. Continue standard crop scouting."
    if temp > 35:
        weather_risk = "High"
        weather_mitigation = "Extreme heat detected. Apply organic mulch, increase irrigation frequency, and avoid midday field activities."
    elif temp < 12:
        weather_risk = "Medium"
        weather_mitigation = "Cold stress warning. Use row covers to shield sensitive vegetative tissue."
    elif rainfall < 50:
        weather_risk = "High"
        weather_mitigation = "Drought stress. Irrigate crops using drip lines at early morning or evening hours."
    elif rainfall > 250:
        weather_risk = "High"
        weather_mitigation = "Excessive precipitation. Clear field drainage channels immediately to prevent waterlogging."
        
    # Disease Risk
    disease_risk = "Low"
    disease_mitigation = "Favorable weather. Maintain crop rotations and keep weeds clear."
    if humidity > 85 and temp > 28:
        disease_risk = "High"
        disease_mitigation = "High heat and humidity. Leaf blight and fungal spores spread rapidly. Apply copper fungicide protectively."
    elif humidity > 80:
        disease_risk = "Medium"
        disease_mitigation = "Humid conditions present. Ensure wider crop spacing for optimal ventilation."
        
    # Crop Failure Risk
    failure_risk = "Low"
    failure_mitigation = "Soil chemistry and environment are highly supportive. Crop failure risk is minimized."
    if ph < 5.0 or ph > 8.5:
        failure_risk = "High"
        failure_mitigation = "Extreme soil pH inhibits nutrient absorption. Apply agricultural lime (for acid soils) or gypsum (for basic soils)."
    elif n < 25 or p < 15 or k < 15:
        failure_risk = "Medium"
        failure_mitigation = "Severe NPK nutrient deficiencies. Apply balanced compound fertilizers (NPK) or organic manure."
    elif weather_risk == "High":
        failure_risk = "Medium"
        failure_mitigation = "Environmental stress will reduce crop yield. Maintain strict moisture management."
        
    # Market/Price Risk
    market_risk = "Low"
    market_mitigation = "Stable price trends forecast. Sell in regional APMC mandis for balanced profits."
    if rainfall > 250 or temp > 35:
        market_risk = "Medium"
        market_mitigation = "Severe weather could cause regional supply chain bottlenecks. Leverage local storage options to prevent distress selling."
        
    return {
        'weather': {'level': weather_risk, 'mitigation': weather_mitigation},
        'disease': {'level': disease_risk, 'mitigation': disease_mitigation},
        'crop_failure': {'level': failure_risk, 'mitigation': failure_mitigation},
        'market': {'level': market_risk, 'mitigation': market_mitigation}
    }

def generate_smart_alerts(n, p, k, ph, temp, humidity, rainfall, lang='en'):
    alerts = []
    
    if temp > 37:
        alerts.append({
            'type': 'danger',
            'category': 'Weather Warning',
            'message': "Heatwave warning! Crop moisture depletion is highly accelerated."
        })
    elif rainfall < 40:
        alerts.append({
            'type': 'warning',
            'category': 'Irrigation Advisory',
            'message': "Dry spell detected. Soil moisture is below threshold; please schedule drip irrigation."
        })
    elif rainfall > 280:
        alerts.append({
            'type': 'danger',
            'category': 'Flood Warning',
            'message': "Heavy downpour expected. Clear drainage to prevent standing water accumulation."
        })
        
    if humidity > 85 and temp > 28:
        alerts.append({
            'type': 'danger',
            'category': 'Pathogen Outbreak Alert',
            'message': "Favorable conditions for fungal blight spores. Monitor leaves closely."
        })
        
    if n < 30:
        alerts.append({
            'type': 'warning',
            'category': 'Nutrient Deficiency',
            'message': "Nitrogen levels are critically low. Foliar application of urea recommended."
        })
    if ph < 5.5:
        alerts.append({
            'type': 'warning',
            'category': 'Soil Acidification',
            'message': "Highly acidic soil detected. Apply agricultural lime to restore soil pH."
        })
        
    if lang != 'en':
        for alert in alerts:
            alert['category'] = translate_text(alert['category'], lang)
            alert['message'] = translate_text(alert['message'], lang)
            
    return alerts

# ==========================================================
# WEATHER API INTEGRATION & SIMULATOR
# ==========================================

def get_weather_data(city):
    """
    Fetch weather information using OpenWeather API.
    If API Key is missing or request fails, falls back to a high-fidelity simulation.
    """
    api_key = Config.OPENWEATHER_API_KEY
    if api_key:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        try:
            res = requests.get(url, timeout=5)
            if res.status_code == 200:
                data = res.json()
                
                # Fetch forecast if current weather succeeded
                forecast_url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={api_key}&units=metric"
                forecast_res = requests.get(forecast_url, timeout=5)
                rain_forecast = "Low probability of precipitation"
                if forecast_res.status_code == 200:
                    f_data = forecast_res.json()
                    # Look at next few steps to see if rain is predicted
                    for item in f_data.get('list', [])[:5]:
                        for w in item.get('weather', []):
                            if 'rain' in w.get('main', '').lower() or 'drizzle' in w.get('main', '').lower():
                                rain_forecast = f"Light rain expected around {datetime.fromtimestamp(item['dt']).strftime('%I %p')}"
                                break
                
                return {
                    'city': data['name'],
                    'temp': data['main']['temp'],
                    'humidity': data['main']['humidity'],
                    'wind_speed': round(data['wind']['speed'] * 3.6, 1),  # convert m/s to km/h
                    'description': data['weather'][0]['description'].capitalize(),
                    'icon': data['weather'][0]['icon'],
                    'rain_prediction': rain_forecast,
                    'alert': "No severe weather alerts active in this area."
                }
        except Exception as e:
            print(f"Weather API request failed: {e}")
            
    # Mock Weather Generator (Fallback)
    # Use standard hash of city name to generate consistent realistic forecasts per city
    import hashlib
    city_hash = int(hashlib.md5(city.lower().encode('utf-8')).hexdigest(), 16)
    
    # Base values based on hash
    temp = 22.0 + (city_hash % 15)  # 22.0 to 37.0 C
    humidity = 40 + (city_hash % 50) # 40% to 90%
    wind = 5.0 + (city_hash % 20)    # 5 to 25 km/h
    
    # Description
    desc_idx = city_hash % 4
    descriptions = ["Clear Sky", "Scattered Clouds", "Overcast", "Light Showers"]
    icons = ["01d", "03d", "04d", "10d"]
    desc = descriptions[desc_idx]
    icon = icons[desc_idx]
    
    # Rain forecasts and alerts
    rain_predictions = [
        "Dry conditions will persist for the next 48 hours.",
        "Scattered rain clouds moving in; 30% chance of showers tomorrow morning.",
        "Heavy storm cells forming; expect precipitation within 12 hours.",
        "Monsoon showers expected throughout the week."
    ]
    rain = rain_predictions[city_hash % len(rain_predictions)]
    
    alert = "No severe weather alerts active."
    if temp > 35:
        alert = "HEAT WARNING: Extreme temperatures forecasted. Rest crops during peak sunlight."
    elif humidity > 85 and temp > 28:
        alert = "FUNGI ALERT: High heat and humidity increase risk of Leaf Blight. Treat crops protectively."
        
    return {
        'city': city.title(),
        'temp': round(temp, 1),
        'humidity': humidity,
        'wind_speed': round(wind, 1),
        'description': desc,
        'icon': icon,
        'rain_prediction': rain,
        'alert': alert
    }


# ==========================================
# REPORT GENERATION & PDF EXPORT
# ==========================================

@app.route('/download-report/<int:prediction_id>')
@login_required
def download_report(prediction_id):
    """
    Retrieve logged prediction, design a clean PDF template in ReportLab,
    and download it to the user.
    """
    user_id = session['user_id']
    pred = db_manager.get_prediction_by_id(prediction_id, user_id)
    if not pred:
        flash("Report not found or permission denied.", "danger")
        return redirect(url_for('history'))
        
    # Generate QR Code verification image
    qr_image = None
    if pred.get('verification_uuid'):
        verify_url = f"{request.url_root}verify/{pred['verification_uuid']}"
        qr_api_url = f"https://api.qrserver.com/v1/create-qr-code/?size=150x150&data={requests.utils.quote(verify_url)}"
        try:
            qr_res = requests.get(qr_api_url, timeout=5)
            if qr_res.status_code == 200:
                qr_bytes = BytesIO(qr_res.content)
                qr_image = Image(qr_bytes, width=100, height=100)
        except Exception as e:
            print(f"Failed to generate QR code: {e}")
        
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, 
        pagesize=letter,
        rightMargin=40, 
        leftMargin=40, 
        topMargin=40, 
        bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'ReportTitle',
        parent=styles['Heading1'],
        fontSize=22,
        textColor=colors.HexColor('#1b5e20'),
        spaceAfter=15,
        alignment=0
    )
    
    section_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#2e7d32'),
        spaceBefore=12,
        spaceAfter=8
    )
    
    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['BodyText'],
        fontSize=10,
        textColor=colors.HexColor('#263238'),
        spaceAfter=6
    )
    
    bold_style = ParagraphStyle(
        'BoldTextCustom',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    story = []
    
    # Header Logo/Title
    story.append(Paragraph("SMART AGRICULTURE SYSTEM - ANALYSIS REPORT", title_style))
    story.append(Paragraph(f"<b>Generated On:</b> {datetime.now().strftime('%Y-%m-%d %I:%M %p')}", body_style))
    story.append(Paragraph(f"<b>Operator:</b> {session['username']} ({session['email']})", body_style))
    story.append(Paragraph(f"<b>Analysis Category:</b> {pred['module_name']}", body_style))
    story.append(Spacer(1, 15))
    
    # Inputs Table
    story.append(Paragraph("1. Analytical Input Parameters", section_style))
    input_data = [["Parameter Name", "Value"]]
    for key, val in pred['inputs'].items():
        # Clean up keys for display
        display_key = key.replace('_', ' ').title()
        input_data.append([display_key, str(val)])
        
    t_inputs = Table(input_data, colWidths=[200, 250])
    t_inputs.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8f5e9')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.HexColor('#1b5e20')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f9fbe7')]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cfd8dc')),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold')
    ]))
    story.append(t_inputs)
    story.append(Spacer(1, 15))
    
    # Outputs Section
    story.append(Paragraph("2. System Predictions & Insights", section_style))
    
    # Structure text based on module
    mod = pred['module_name']
    out = pred['outputs']
    
    if mod == 'Crop Recommendation':
        recs = out.get('recommendations', [])
        story.append(Paragraph("<b>Top Recommended Cultivars:</b>", bold_style))
        for r in recs:
            story.append(Paragraph(f"• <b>{r['crop']}</b> (Confidence: {round(r['confidence']*100, 1)}%)", body_style))
            story.append(Paragraph(f"  <i>Reasoning:</i> {r['explanation']}", body_style))
            
    elif mod == 'Fertilizer Recommendation':
        story.append(Paragraph(f"<b>Recommended Treatment:</b> {out.get('fertilizer')}", bold_style))
        story.append(Paragraph(f"<b>Primary Focus:</b> {out.get('nutrient_focus')}", body_style))
        story.append(Paragraph(f"<b>Details:</b> {out.get('description')}", body_style))
        story.append(Paragraph(f"<b>Agronomist Reason:</b> {out.get('reason')}", body_style))
        story.append(Spacer(1, 5))
        story.append(Paragraph("<b>Soil Deficit Analysis:</b>", bold_style))
        for d in out.get('deficits', []):
            story.append(Paragraph(f"• {d}", body_style))
            
    elif mod == 'Yield Prediction':
        story.append(Paragraph(f"<b>Expected Yield:</b> {out.get('yield_per_hectare')} Tons / Hectare", bold_style))
        story.append(Paragraph(f"<b>Total Projected Production:</b> {out.get('total_yield')} Tons (across {pred['inputs'].get('area')} hectares)", body_style))
        
    elif mod == 'Price Prediction':
        story.append(Paragraph(f"<b>Forecasted Price:</b> ₹{out.get('predicted_price')} per Quintal (100 kg)", bold_style))
        story.append(Paragraph(f"<b>Target Window:</b> {out.get('month_name')} {out.get('year')}", body_style))
        story.append(Paragraph(f"<b>Current Month Benchmark:</b> ₹{out.get('forecast_values', [0])[0]}", body_style))
        
    elif mod == 'Disease Prediction':
        story.append(Paragraph(f"<b>Condition Diagnosis:</b> {out.get('disease')}", bold_style))
        story.append(Paragraph(f"<b>Confidence:</b> {out.get('confidence')}%", body_style))
        story.append(Paragraph(f"<b>Organic Treatment Plan:</b> {out.get('organic_treatment')}", body_style))
        story.append(Paragraph(f"<b>Chemical Intervention:</b> {out.get('chemical_treatment')}", body_style))
        
        story.append(Spacer(1, 5))
        story.append(Paragraph("<b>Identified Symptoms:</b>", bold_style))
        for s in out.get('symptoms', []):
            story.append(Paragraph(f"• {s}", body_style))
            
        story.append(Spacer(1, 5))
        story.append(Paragraph("<b>Preventative Measures:</b>", bold_style))
        for p_item in out.get('prevention', []):
            story.append(Paragraph(f"• {p_item}", body_style))
            
    # Verification and QR Code section
    if pred.get('verification_uuid'):
        story.append(Spacer(1, 15))
        story.append(Paragraph("3. Secure Certificate Verification", section_style))
        verify_url = f"{request.url_root}verify/{pred['verification_uuid']}"
        verify_text = (
            f"This analysis report is digitally certified by the AgriSmart AI Platform.<br/><br/>"
            f"<b>Verification Link:</b><br/>"
            f"<font color='#1e88e5'>{verify_url}</font><br/><br/>"
            f"Insurers and bankers can scan the QR code to verify this record on our public portal."
        )
        verify_p = Paragraph(verify_text, body_style)
        
        if qr_image:
            t_verify = Table([[qr_image, verify_p]], colWidths=[120, 330])
            t_verify.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('ALIGN', (0,0), (0,0), 'CENTER'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 10),
                ('TOPPADDING', (0,0), (-1,-1), 10),
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f1f8e9')),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dcedc8')),
            ]))
            story.append(t_verify)
        else:
            story.append(verify_p)

    story.append(Spacer(1, 20))
    story.append(Paragraph("<b>Disclaimer:</b> This report is generated by a machine learning model trained on regional agricultural indices. Real-world parameters may vary. Consult local agricultural authorities before conducting major interventions.", ParagraphStyle('Disc', parent=body_style, fontSize=8, textColor=colors.HexColor('#78909c'), fontName='Helvetica-Oblique')))
    
    doc.build(story)
    buffer.seek(0)
    
    clean_module_name = mod.replace(' ', '_').lower()
    return send_file(
        buffer, 
        as_attachment=True, 
        download_name=f"agri_report_{clean_module_name}_{pred['id']}.pdf", 
        mimetype='application/pdf'
    )


if __name__ == '__main__':
    app.run(debug=True)
