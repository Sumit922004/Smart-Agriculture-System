import os
import re
import json
import time
import threading
from io import BytesIO
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_file, send_from_directory, flash, g
from werkzeug.utils import secure_filename
from flask_wtf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import requests

from config import Config
import db_manager

# ML prediction imports
from ml_models.crop_recommendation import predict_recommended_crops
from ml_models.crop_suitability import recommend_for_location
from ml_models.fertilizer_rec import predict_fertilizer
from ml_models.yield_prediction import predict_crop_yield, district_model_crops, district_model_seasons
from ml_models.season_weather import typical_season_weather
from ml_models.price_prediction import predict_price, get_crop_price_trends, CROP_BASE_PRICES
from ml_models.disease_prediction import predict_leaf_disease, SUPPORTED_CROPS
from ml_models.insurance_estimator import estimate_pmfby_premium
from ml_models.crop_calendar import (
    CROP_GROWTH_STAGES, get_calendar_tasks, get_next_task, is_perennial, has_calendar_support
)
from ml_models.soil_ocr import extract_soil_values_from_image
from ml_models.mandi_price_service import get_real_mandi_prices
from ml_models.mandi_finder import best_mandis
from ml_models.crop_profit import compare as compare_crop_profit, default_season as default_profit_season
from ml_models.schemes import SCHEMES, CHECKED as SCHEMES_CHECKED, check as check_schemes, parse_answers as scheme_answers
from ml_models.explain import why_for
from ml_models.weather_alerts import farm_alerts, as_dashboard_alerts, alerts_as_text
from ml_models.outbreak_alerts import user_farm_alerts, nearby_outbreaks, ALERT_CROPS, RADIUS_KM as OUTBREAK_KM, DAYS as OUTBREAK_DAYS
from ml_models.price_outlook import price_outlook, outlook_for_month, covered_crops as price_covered_crops
from ml_models.notification_service import send_alert_notification
from ai_assistant import get_chatbot_response
import i18n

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
# SECURITY: CSRF PROTECTION & RATE LIMITING
# ==========================================

# CSRF protection on every state-changing request (POST/PUT/PATCH/DELETE).
# Every <form> in templates/ carries a hidden csrf_token field (see base.html's
# {% macro csrf_field() %} used throughout), and every JS fetch() that POSTs
# sends the token via the X-CSRFToken header (see static/js/main.js).
csrf = CSRFProtect(app)

# Rate limiting. The in-memory storage below is fine for this app's single
# dev-server-process deployment; running multiple worker processes in
# production needs a shared backend (e.g. Redis) -- see DEPLOY.md.
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=["200 per hour"],
    storage_uri="memory://"
)

# ==========================================
# AUTHENTICATION DECORATORS
# ==========================================

def clear_session_keep_language():
    """Log out but keep the farmer's language, so the login page stays in it."""
    lang = session.get('lang')
    session.clear()
    if lang:
        session['lang'] = lang


def login_required(f):
    """Decorator to protect routes requiring user login."""
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for('login'))
        if not db_manager.get_user_by_id(session['user_id']):
            clear_session_keep_language()
            flash("Your session has expired. Please log in again.", "warning")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.context_processor
def inject_user():
    """Inject current username and the language settings into all templates."""
    lang = current_lang()
    return dict(current_user=session.get('username'), lang=lang, languages=i18n.LANGUAGES,
                language_names=i18n.ENGLISH_NAMES, mt_notice=i18n.MT_NOTICE.get(lang),
                js_i18n=lambda: i18n.js_strings(lang))


def current_lang():
    lang = session.get('lang', 'en')
    return lang if lang in i18n.LANGUAGES else 'en'


@app.after_request
def translate_response(response):
    """Show every page in the farmer's language. Visible text is machine-translated and
    cached (see i18n.py); hand-written alert text and numbers pass through unchanged.
    JSON error messages from the API are translated too, so status lines match the page."""
    lang = current_lang()
    if lang == 'en' or response.direct_passthrough:
        return response
    if response.mimetype == 'text/html':
        response.set_data(i18n.translate_html(response.get_data(as_text=True), lang))
    elif response.mimetype == 'application/json':
        data = response.get_json(silent=True)
        if isinstance(data, dict) and any(isinstance(data.get(k), str) for k in ('error', 'message')):
            for k in ('error', 'message'):
                if isinstance(data.get(k), str):
                    data[k] = i18n.translate(data[k], lang)
            response.set_data(json.dumps(data, ensure_ascii=False))
    return response


app.jinja_env.globals['why_for'] = why_for


@app.template_filter('inr')
def format_inr(value):
    """Indian digit grouping: 1234567 -> 12,34,567 (rounded to whole rupees)."""
    n = int(round(abs(float(value))))
    s = str(n)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ','.join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1])
        s = f'{head},{tail}'
    return ('-' if float(value) < 0 and n else '') + s


@app.route('/api/feedback', methods=['POST'])
@limiter.limit("30 per hour")
@login_required
def api_feedback():
    """'Was this correct?' on a result page. Only the owner of a result can rate it."""
    data = request.get_json(silent=True) or {}
    prediction_id = data.get('prediction_id')
    verdict = data.get('verdict')
    actual = (data.get('actual') or '').strip()[:300] or None
    if not isinstance(prediction_id, int) or verdict not in db_manager.FEEDBACK_VERDICTS:
        return jsonify({'error': 'Invalid feedback.'}), 400
    module = db_manager.save_feedback(session['user_id'], prediction_id, verdict, actual)
    if module is None:
        return jsonify({'error': 'Result not found.'}), 404
    return jsonify({'ok': True})


# ==========================================
# AUTHENTICATION ROUTES
# ==========================================

@app.route('/register', methods=['GET', 'POST'])
@limiter.limit("10 per hour", methods=["POST"])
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
@limiter.limit("10 per minute", methods=["POST"])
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
            saved_lang = (db_manager.get_user_by_id(user['id']) or {}).get('language')
            if saved_lang in i18n.LANGUAGES:
                session['lang'] = saved_lang
            elif session.get('lang') in i18n.LANGUAGES:
                db_manager.update_user_language(user['id'], session['lang'])
            flash("Welcome back!", "success")  # no name: page text is cached per sentence
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid credentials. Please try again.", "danger")
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    clear_session_keep_language()
    flash("You have been logged out.", "info")
    return redirect(url_for('login'))


# ==========================================
# MAIN INTERFACE & MODULE ROUTES
# ==========================================

@app.route('/service-worker.js')
def service_worker():
    """
    Served from the root path (not /static/) so its default scope covers the
    whole app -- a service worker registered from /static/service-worker.js
    would only be allowed to control requests under /static/, not page
    navigations like /dashboard or /crop-calendar. Built as a plain Response
    (not send_from_directory) to avoid a Content-Disposition header, which
    some browsers reject on a service worker script fetch.
    """
    sw_path = os.path.join(app.static_folder, 'service-worker.js')
    with open(sw_path, 'r', encoding='utf-8') as f:
        content = f.read()
    response = app.response_class(content, mimetype='application/javascript')
    response.headers['Cache-Control'] = 'no-cache'
    response.headers['Service-Worker-Allowed'] = '/'
    return response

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
    notification_channel = db_manager.get_user_by_id(user_id).get('alert_channel', 'none')
    
    # The farmer's own last soil test (from Crop Recommendation). No defaults: without one,
    # the dashboard asks for it instead of scoring made-up values.
    latest_pred = db_manager.get_latest_crop_prediction(user_id)
    soil = None
    if latest_pred and latest_pred.get('inputs') and latest_pred['inputs'].get('N') is not None:
        i = latest_pred['inputs']
        soil = {'N': i.get('N'), 'P': i.get('P'), 'K': i.get('K'), 'ph': i.get('ph'),
                'date': str(latest_pred['created_at'])[:10]}

    lang = current_lang()
    user = db_manager.get_user_by_id(user_id)
    alerts, farm_weather = build_user_alerts(user, lang)

    # Weather chip: only for the farmer's saved farm (no stand-in city).
    weather = None
    if user.get('farm_lat') is not None:
        weather = get_weather_data(user['farm_name'] or 'My farm', user['farm_lat'], user['farm_lon'])
        if weather.get('error') or weather.get('source') != 'live':
            weather = None

    # Upcoming crop calendar tasks (nearest stage per active calendar, soonest first)
    calendars = db_manager.get_user_calendars(user_id)
    upcoming_tasks = []
    for cal in calendars:
        next_task = get_next_task(cal['crop'], cal['sowing_date'])
        if next_task:
            upcoming_tasks.append({
                'calendar_id': cal['id'],
                'crop': cal['crop'].capitalize(),
                'label': cal['label'],
                'stage': next_task['stage'],
                'date': next_task['date'],
                'days_away': next_task['days_away'],
                'tasks': next_task['tasks']
            })
    upcoming_tasks.sort(key=lambda t: t['days_away'])
    upcoming_tasks = upcoming_tasks[:5]

    return render_template(
        'dashboard.html',
        history=history,
        stats=stats,
        weather=weather,
        soil=soil,
        alerts=alerts,
        active_lang=lang,
        upcoming_tasks=upcoming_tasks,
        notification_channel=notification_channel,
        farm_saved=user.get('farm_lat') is not None,
        farm_name=user.get('farm_name'),
        farm_weather=farm_weather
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
            
            lat = request.form.get('latitude', type=float)
            lng = request.form.get('longitude', type=float)
            if lat is None or lng is None or not (-90 <= lat <= 90 and -180 <= lng <= 180):
                lat = lng = None
            # The map starts on a default pin, so only a place the farmer actually
            # chose (search, GPS, map click) counts as a location.
            location_chosen = request.form.get('location_chosen') == '1' and lat is not None

            inputs = {
                'N': n, 'P': p, 'K': k, 'temp': temp, 'humidity': humidity, 'ph': ph, 'rainfall': rainfall,
                'latitude': lat, 'longitude': lng, 'location_chosen': location_chosen,
                'location_name': request.form.get('location_name', '').strip()[:80] if location_chosen else ''
            }

            location_result = None
            if location_chosen:
                try:
                    location_result = recommend_for_location(lat, lng, ph)
                except Exception as e:
                    print(f"Location-based recommendation failed, using soil-only model: {e}")
                    flash("Real climate data for your location couldn't be loaded right now, so these "
                          "results use the soil-only model.", "warning")

            if location_result:
                top_3, other_crops, feature_importance, nearest, location_climate = location_result
                shap_contributions = None
                mode = 'location'
            else:
                top_3, feature_importance, shap_contributions = predict_recommended_crops(n, p, k, temp, humidity, ph, rainfall)
                mode = 'soil'
            result = top_3
            
            # Log to history
            g.prediction_id, _ = db_manager.add_prediction(
                session['user_id'], 
                'Crop Recommendation', 
                inputs, 
                {
                    'recommendations': top_3,
                    'feature_importance': feature_importance,
                    'shap_contributions': shap_contributions,
                    'mode': mode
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
        inputs=inputs,
        mode=mode if 'mode' in locals() else None,
        other_crops=other_crops if 'other_crops' in locals() else [],
        nearest=nearest if 'nearest' in locals() else None,
        location_climate=location_climate if 'location_climate' in locals() else None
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
            
            # Log to history
            g.prediction_id, _ = db_manager.add_prediction(
                session['user_id'],
                'Fertilizer Recommendation',
                inputs,
                result
            )
            flash("Fertilizer recommendation computed successfully!", "success")
        except Exception as e:
            flash(f"Error computing fertilizer recommendation: {str(e)}", "danger")
            
    # Every crop in the app's main taxonomy is selectable here. Crops without
    # real fertilizer training data (see FERTILIZER_CROPS) get a transparent
    # rule-based recommendation instead of an ML one -- predict_fertilizer()
    # decides which, and the template shows which one ran.
    supported_crops = sorted(list(CROP_BASE_PRICES.keys()))
    return render_template('fertilizer.html', result=result, inputs=inputs, crops=supported_crops)

@app.route('/disease-prediction', methods=['GET', 'POST'])
@limiter.limit("20 per hour", methods=["POST"])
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
                # Save uploaded image. secure_filename() strips path separators and
                # anything else that could escape UPLOAD_FOLDER (e.g. a filename of
                # "../../etc/passwd") -- the raw client-supplied name is never
                # trusted for a filesystem path.
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_original_name = secure_filename(file.filename) or 'upload.jpg'
                secure_name = f"user_{session['user_id']}_{timestamp}_{safe_original_name}"
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_name)
                file.save(file_path)
                
                crop = request.form.get('crop', '')
                crop = crop if crop in SUPPORTED_CROPS else None
                result = predict_leaf_disease(file_path, crop=crop)
                result['crop_picked'] = crop
                filename = secure_name
                
                # Extract coordinates
                lat = request.form.get('latitude')
                lng = request.form.get('longitude')
                lat = float(lat) if lat else None
                lng = float(lng) if lng else None
                
                # Log to history (store relative file path for rendering)
                inputs = {'image_file': secure_name, 'latitude': lat, 'longitude': lng, 'crop': crop}
                g.prediction_id, _ = db_manager.add_prediction(
                    session['user_id'],
                    'Disease Prediction',
                    inputs,
                    result,
                    latitude=lat,
                    longitude=lng
                )
                flash("Image classification complete!", "success")
                # Has anyone nearby found the same disease recently? (Their reports, not this one.)
                if lat is not None and lng is not None and result.get('status') == 'Infected':
                    same = [o for o in nearby_outbreaks(lat, lng, user_id=session['user_id'])
                            if o['disease'] == result.get('disease')]
                    result['nearby_reports'] = same[0] if same else {'others': 0}
            except Exception as e:
                flash(f"Error classifying plant leaf image: {str(e)}", "danger")
                
    return render_template('disease.html', result=result, filename=filename,
                           outbreak_km=OUTBREAK_KM, outbreak_days=OUTBREAK_DAYS)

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
            season = request.form.get('season', 'Kharif')
            if season not in district_model_seasons():
                season = 'Kharif'
            lat = request.form.get('latitude', type=float)
            lon = request.form.get('longitude', type=float)
            if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                lat = lon = None
            location_name = request.form.get('location_name', '').strip()[:80]

            inputs = {
                'crop': crop,
                'area': area,
                'rainfall': rainfall,
                'temperature': temp,
                'humidity': humidity,
                'fertilizer': fertilizer,
                'season': season,
                'latitude': lat,
                'longitude': lon,
                'location_name': location_name if lat is not None else '',
            }

            result = predict_crop_yield(crop, area, rainfall, temp, humidity, fertilizer,
                                        lat=lat, lon=lon, season=season)
            result['location_name'] = inputs['location_name']
            
            # Log
            g.prediction_id, _ = db_manager.add_prediction(
                session['user_id'],
                'Yield Prediction',
                inputs,
                result
            )
            flash("Yield prediction calculated successfully!", "success")
        except Exception as e:
            flash(f"Error predicting yield: {str(e)}", "danger")
            
    district_crops = set(district_model_crops())
    supported_crops = sorted(set(CROP_BASE_PRICES) | district_crops)
    return render_template('yield.html', result=result, inputs=inputs, crops=supported_crops,
                           district_crops=sorted(district_crops), seasons=district_model_seasons())


@app.route('/api/season-weather')
@limiter.limit("30 per minute")
@login_required
def api_season_weather():
    lat = request.args.get('lat', type=float)
    lng = request.args.get('lng', type=float)
    season = request.args.get('season', '')
    if lat is None or lng is None or not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return jsonify({'error': 'Missing or invalid lat/lng parameters'}), 400
    try:
        return jsonify(typical_season_weather(lat, lng, season))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except (requests.exceptions.RequestException, KeyError) as e:
        print(f"Season weather lookup failed: {e}")
        return jsonify({'error': 'Real season weather is unavailable right now. Enter the values manually.'}), 503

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
            lat = request.form.get('latitude', type=float)
            lon = request.form.get('longitude', type=float)
            if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
                lat = lon = None
            max_km = request.form.get('max_km', 150, type=int)
            max_km = max_km if max_km in (50, 100, 150, 200, 300) else 150

            inputs = {
                'crop': crop,
                'month': month,
                'year': year,
                'fuel_price': fuel_price,
                'mileage': mileage,
                'quantity': quantity,
                'latitude': lat,
                'longitude': lon,
                'location_name': request.form.get('location_name', '').strip()[:80] if lat is not None else '',
                'max_km': max_km,
            }
            
            real_mandi = get_real_mandi_prices(crop)
            anchor = real_mandi.get('average_modal_price') if real_mandi.get('records') else None
            anchor_month = None
            if anchor:
                try:
                    anchor_month = datetime.strptime(real_mandi['latest_date'], '%d/%m/%Y')
                except (KeyError, ValueError):
                    anchor = None
            outlook = price_outlook(crop, anchor_per_quintal=anchor, anchor_month=anchor_month)
            if outlook is None and anchor:
                outlook = price_outlook(crop)  # live price is beyond the outlook window: fall back to retail basis
            target_note = None
            if outlook:
                row = outlook_for_month(outlook, month, year)
                if row is None:
                    first, last = outlook['outlook'][0], outlook['outlook'][-1]
                    row = last if datetime(year, month, 1) > last['month'].to_pydatetime() else None
                    target_note = (f"The outlook covers {first['label']} to {last['label']}; showing "
                                   + (f"{last['label']}." if row else f"the latest real price ({outlook['latest_month']})."))
                predicted_price = row['price'] if row else outlook['latest_price']
                chart_data = {'history_labels': outlook['history_labels'], 'history_values': outlook['history_values'],
                              'forecast_labels': [r['label'] for r in outlook['outlook']],
                              'forecast_values': [r['price'] for r in outlook['outlook']],
                              'current_price': outlook['latest_price']}
            else:
                predicted_price = predict_price(crop, month, year)
                chart_data = get_crop_price_trends(crop)

            best = None
            if lat is not None:
                try:
                    best = best_mandis(crop, lat, lon, quantity, fuel_price, mileage, max_km=max_km)
                except Exception as e:
                    print(f'Best-mandi comparison failed: {e}')
                    best = {'error': 'Nearby mandi prices could not be loaded right now. Please try again shortly.'}

            result = {
                'predicted_price': predicted_price,
                'crop_title': crop.capitalize(),
                'month_name': datetime(2000, month, 1).strftime('%B'),
                'year': year,
                'best_mandis': best,
                'real_mandi': real_mandi,
                'outlook': ({k: v for k, v in outlook.items() if k != 'outlook'}
                            | {'rows': [{k: v for k, v in r.items() if k != 'month'} for r in outlook['outlook']]})
                           if outlook else None,
                'target_note': target_note,
            }

            # Log (real mandi data is live/external -- keep it out of the stored
            # snapshot so History/PDF reports reflect the model's own prediction)
            g.prediction_id, _ = db_manager.add_prediction(
                session['user_id'],
                'Price Prediction',
                inputs,
                {**{k: v for k, v in result.items() if k != 'real_mandi'}, **chart_data}
            )
            flash("Price forecast complete!", "success")
        except Exception as e:
            flash(f"Error forecasting prices: {str(e)}", "danger")
            
    supported_crops = sorted(set(CROP_BASE_PRICES) | set(price_covered_crops()))
    return render_template('price.html', result=result, inputs=inputs, crops=supported_crops, chart_data=chart_data,
                           real_price_crops=price_covered_crops())


PROFIT_SEASONS = ['Kharif', 'Rabi', 'Summer']


@app.route('/crop-profit', methods=['GET', 'POST'])
@limiter.limit("20 per hour", methods=["POST"])
@login_required
def crop_profit():
    """Which crop earns most here: expected profit per acre from real yields, harvest prices
    and official costs (ml_models/crop_profit.py)."""
    user = db_manager.get_user_by_id(session['user_id'])
    inputs = {'season': default_profit_season(datetime.now().month), 'acres': 1.0,
              'latitude': user.get('farm_lat'), 'longitude': user.get('farm_lon'),
              'location_name': user.get('farm_name') or ''}
    result = None
    if request.method == 'POST':
        try:
            inputs.update({
                'season': request.form.get('season') if request.form.get('season') in PROFIT_SEASONS else inputs['season'],
                'acres': min(max(float(request.form.get('acres') or 1), 0.1), 1000.0),
                'latitude': float(request.form['latitude']), 'longitude': float(request.form['longitude']),
                'location_name': request.form.get('location_name', '')[:120],
            })
        except (KeyError, ValueError):
            flash("Please pick your village or town from the list first.", "warning")
        else:
            try:
                weather = typical_season_weather(inputs['latitude'], inputs['longitude'], inputs['season'])
            except (requests.exceptions.RequestException, ValueError):
                weather = None  # falls back to the district's recorded yields
            result = compare_crop_profit(inputs['latitude'], inputs['longitude'], inputs['season'],
                                         acres=inputs['acres'], weather=weather)
            if 'error' in result:
                flash(result['error'], "warning")
                result = None
            else:
                g.prediction_id, _ = db_manager.add_prediction(
                    session['user_id'], 'Crop Profit', inputs,
                    {'district': result['district'], 'season': result['season'],
                     'top': [{'crop': r['crop'], 'profit_acre': round(r['profit_acre'])} for r in result['ranked'][:5]]},
                    inputs['latitude'], inputs['longitude'])
    return render_template('crop_profit.html', result=result, inputs=inputs, seasons=PROFIT_SEASONS)


@app.route('/schemes')
@login_required
def schemes():
    """Government scheme guide with an eligibility check (ml_models/schemes.py). Answers come
    in the query string and are not stored."""
    answered = 'land' in request.args
    answers = scheme_answers(request.args) if answered else None
    return render_template('schemes.html', schemes=check_schemes(answers) if answered else SCHEMES,
                           answers=answers, answered=answered, checked=SCHEMES_CHECKED)

@app.route('/insurance-calculator', methods=['GET', 'POST'])
@login_required
def insurance_calculator():
    result = None
    inputs = None

    if request.method == 'POST':
        try:
            crop = request.form['crop']
            season = request.form['season']
            area = float(request.form['area'])

            inputs = {'crop': crop, 'season': season, 'area': area}

            # Estimate
            result = estimate_pmfby_premium(crop, area, season)

            # Log to history
            db_manager.add_prediction(
                session['user_id'],
                'Insurance Estimate',
                inputs,
                result
            )
            flash("Insurance premium estimate computed successfully!", "success")
        except Exception as e:
            flash(f"Error computing insurance estimate: {str(e)}", "danger")

    supported_crops = sorted(list(CROP_BASE_PRICES.keys()))
    return render_template('insurance.html', result=result, inputs=inputs, crops=supported_crops)

@app.route('/disease-map')
@login_required
def disease_map():
    user = db_manager.get_user_by_id(session['user_id'])
    near = None
    if user and user.get('farm_lat') is not None:
        near = nearby_outbreaks(user['farm_lat'], user['farm_lon'], user_id=user['id'])
    return render_template('disease_map.html', near=near, farm_name=(user or {}).get('farm_name'),
                           outbreak_km=OUTBREAK_KM, outbreak_days=OUTBREAK_DAYS)

@app.route('/crop-calendar', methods=['GET', 'POST'])
@login_required
def crop_calendar():
    user_id = session['user_id']

    if request.method == 'POST':
        crop = request.form.get('crop', '').strip()
        sowing_date_str = request.form.get('sowing_date', '').strip()
        area = request.form.get('area')
        label = request.form.get('label', '').strip() or None
        field_id = request.form.get('field_id') or None
        if field_id:
            field_id = int(field_id) if db_manager.get_field_by_id(int(field_id), user_id) else None

        try:
            if is_perennial(crop):
                flash(
                    f"{crop.capitalize()} is a perennial crop (takes years to first bear fruit, "
                    "then fruits annually) — a sowing-to-harvest calendar doesn't apply to it. "
                    "Calendars are available for annual field crops.",
                    "warning"
                )
            elif not has_calendar_support(crop):
                flash(f"'{crop}' isn't a recognized crop for the calendar.", "danger")
            else:
                sowing_date = datetime.strptime(sowing_date_str, '%Y-%m-%d').date()
                area_val = float(area) if area else None
                db_manager.add_crop_calendar(user_id, crop, sowing_date_str, area_val, label, field_id)
                flash(f"Crop calendar created for {crop.capitalize()}!", "success")
        except ValueError:
            flash("Please provide a valid sowing date (and area, if entered).", "danger")

        return redirect(url_for('crop_calendar'))

    calendars = db_manager.get_user_calendars(user_id)
    calendar_cards = []
    for cal in calendars:
        next_task = get_next_task(cal['crop'], cal['sowing_date'])
        calendar_cards.append({**cal, 'next_task': next_task})

    annual_crops = sorted(CROP_GROWTH_STAGES.keys())
    user_fields = db_manager.get_user_fields(user_id)
    return render_template('crop_calendar.html', calendars=calendar_cards, annual_crops=annual_crops, user_fields=user_fields)

@app.route('/crop-calendar/<int:calendar_id>')
@login_required
def crop_calendar_detail(calendar_id):
    user_id = session['user_id']
    cal = db_manager.get_crop_calendar_by_id(calendar_id, user_id)
    if not cal:
        flash("Calendar not found.", "danger")
        return redirect(url_for('crop_calendar'))

    timeline = get_calendar_tasks(cal['crop'], cal['sowing_date'])
    return render_template('crop_calendar_detail.html', calendar=cal, timeline=timeline)

@app.route('/crop-calendar/<int:calendar_id>/delete', methods=['POST'])
@login_required
def crop_calendar_delete(calendar_id):
    user_id = session['user_id']
    db_manager.delete_crop_calendar(calendar_id, user_id)
    flash("Crop calendar removed.", "info")
    return redirect(url_for('crop_calendar'))

# ==========================================
# EXPENSE & PROFIT LEDGER
# ==========================================

EXPENSE_CATEGORIES = ['Seeds', 'Fertilizer', 'Pesticide', 'Labor', 'Irrigation', 'Equipment/Rental', 'Transport', 'Other']

@app.route('/ledger', methods=['GET', 'POST'])
@login_required
def ledger():
    user_id = session['user_id']

    if request.method == 'POST':
        entry_type = request.form.get('entry_type')
        entry_date_str = request.form.get('entry_date', '').strip()
        crop = request.form.get('crop', '').strip() or None
        note = request.form.get('note', '').strip() or None
        field_id = request.form.get('field_id') or None
        if field_id:
            field_id = int(field_id) if db_manager.get_field_by_id(int(field_id), user_id) else None

        try:
            entry_date = datetime.strptime(entry_date_str, '%Y-%m-%d').date()

            if entry_type == 'expense':
                category = request.form.get('category', '').strip()
                amount = float(request.form['amount'])
                if category not in EXPENSE_CATEGORIES:
                    raise ValueError("Invalid expense category.")
                if amount <= 0:
                    raise ValueError("Amount must be greater than zero.")
                db_manager.add_ledger_entry(user_id, 'expense', entry_date.isoformat(), category, amount, crop=crop, note=note, field_id=field_id)
                flash(f"Logged ₹{amount:,.2f} expense ({category}).", "success")

            elif entry_type == 'revenue':
                quantity = request.form.get('quantity')
                amount = float(request.form['amount'])
                if not crop:
                    raise ValueError("Crop is required for a sale entry.")
                if amount <= 0:
                    raise ValueError("Amount must be greater than zero.")
                quantity_val = float(quantity) if quantity else None
                db_manager.add_ledger_entry(user_id, 'revenue', entry_date.isoformat(), 'Sale', amount, crop=crop, quantity=quantity_val, note=note, field_id=field_id)
                flash(f"Logged ₹{amount:,.2f} revenue from {crop.capitalize()}.", "success")

            else:
                flash("Unrecognized entry type.", "danger")

        except (ValueError, KeyError) as e:
            flash(f"Could not save entry: {str(e) if isinstance(e, ValueError) else 'missing required field'}", "danger")

        return redirect(url_for('ledger'))

    entries = db_manager.get_ledger_entries(user_id)
    summary = db_manager.get_ledger_summary(user_id)
    supported_crops = sorted(list(CROP_BASE_PRICES.keys()))
    user_fields = db_manager.get_user_fields(user_id)
    return render_template(
        'ledger.html',
        entries=entries,
        summary=summary,
        crops=supported_crops,
        expense_categories=EXPENSE_CATEGORIES,
        user_fields=user_fields
    )

@app.route('/ledger/<int:entry_id>/delete', methods=['POST'])
@login_required
def ledger_delete(entry_id):
    user_id = session['user_id']
    db_manager.delete_ledger_entry(entry_id, user_id)
    flash("Ledger entry removed.", "info")
    return redirect(url_for('ledger'))

# ==========================================
# FARMER-TO-BUYER MARKETPLACE
# ==========================================

@app.route('/marketplace', methods=['GET', 'POST'])
@login_required
def marketplace():
    user_id = session['user_id']

    if request.method == 'POST':
        crop = request.form.get('crop', '').strip()
        location_text = request.form.get('location_text', '').strip()
        contact_phone = request.form.get('contact_phone', '').strip()
        note = request.form.get('note', '').strip() or None

        try:
            quantity = float(request.form['quantity_quintals'])
            price = float(request.form['price_per_quintal'])

            if not crop:
                raise ValueError("Crop is required.")
            if quantity <= 0:
                raise ValueError("Quantity must be greater than zero.")
            if price <= 0:
                raise ValueError("Price must be greater than zero.")
            if not location_text:
                raise ValueError("Location is required so buyers know where to collect from.")
            digits_only = re.sub(r'\D', '', contact_phone)
            if len(digits_only) < 7:
                raise ValueError("Please enter a valid contact phone number.")

            db_manager.add_listing(user_id, crop, quantity, price, location_text, contact_phone, note)
            flash(f"Listing posted: {quantity}q of {crop.capitalize()} at ₹{price}/quintal.", "success")
        except (ValueError, KeyError) as e:
            flash(f"Could not post listing: {str(e) if isinstance(e, ValueError) else 'missing required field'}", "danger")

        return redirect(url_for('marketplace'))

    crop_filter = request.args.get('crop', '').strip() or None
    listings = db_manager.get_active_listings(crop=crop_filter)

    # Attach a current reference price so buyers/sellers can judge if the asking price is fair
    for listing in listings:
        ref_price = CROP_BASE_PRICES.get(listing['crop'].lower())
        listing['reference_price'] = ref_price
        listing['total_value'] = round(listing['quantity_quintals'] * listing['price_per_quintal'], 2)
        listing['is_own'] = listing['user_id'] == user_id

    my_listings = db_manager.get_user_listings(user_id)
    supported_crops = sorted(list(CROP_BASE_PRICES.keys()))
    return render_template(
        'marketplace.html',
        listings=listings,
        my_listings=my_listings,
        crops=supported_crops,
        crop_filter=crop_filter
    )

@app.route('/marketplace/<int:listing_id>/sold', methods=['POST'])
@login_required
def marketplace_mark_sold(listing_id):
    db_manager.mark_listing_sold(listing_id, session['user_id'])
    flash("Listing marked as sold.", "info")
    return redirect(url_for('marketplace'))

@app.route('/marketplace/<int:listing_id>/delete', methods=['POST'])
@login_required
def marketplace_delete(listing_id):
    db_manager.delete_listing(listing_id, session['user_id'])
    flash("Listing removed.", "info")
    return redirect(url_for('marketplace'))

# ==========================================
# SMS / WHATSAPP ALERT NOTIFICATIONS
# ==========================================

@app.route('/notification-settings', methods=['GET', 'POST'])
@login_required
def notification_settings():
    user_id = session['user_id']

    if request.method == 'POST':
        phone_number = request.form.get('phone_number', '').strip()
        alert_channel = request.form.get('alert_channel', 'none')

        if alert_channel not in ('sms', 'whatsapp', 'none'):
            alert_channel = 'none'

        if alert_channel != 'none':
            digits_only = re.sub(r'\D', '', phone_number)
            if len(digits_only) < 7 or not phone_number.startswith('+'):
                flash("Please enter your phone number in international format, e.g. +919876543210.", "danger")
                return redirect(url_for('notification_settings'))

        lat = request.form.get('latitude', type=float)
        lon = request.form.get('longitude', type=float)
        if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
            farm_name = request.form.get('farm_name', '').strip()[:80] or 'My farm'
            db_manager.update_farm_location(user_id, lat, lon, farm_name)
        db_manager.update_user_crops(user_id, [c for c in request.form.getlist('crops') if c in ALERT_CROPS])

        db_manager.update_notification_settings(user_id, phone_number or None, alert_channel)
        flash("Notification preferences saved.", "success")
        return redirect(url_for('notification_settings'))

    user = db_manager.get_user_by_id(user_id)
    return render_template('notification_settings.html', user=user, farm_alerts=user_farm_alerts(user, current_lang()),
                           alert_crops=ALERT_CROPS, my_crops=db_manager.user_crops(user))

@app.route('/api/send-alerts', methods=['POST'])
@limiter.limit("10 per hour")
@login_required
def api_send_alerts():
    user_id = session['user_id']
    user = db_manager.get_user_by_id(user_id)

    if not user or user.get('alert_channel', 'none') == 'none':
        return jsonify({'error': 'No notification channel selected. Set one up on the Notification Settings page.'}), 400

    # Same alerts as the dashboard: real forecast for the saved farm + the farmer's own soil test.
    alerts, _ = build_user_alerts(user, current_lang())
    if not alerts:
        return jsonify({'error': 'Nothing to send yet. Save your farm location on the Notification Settings page.'}), 400

    result = send_alert_notification(user['phone_number'], user['alert_channel'], alerts)
    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result)

# ==========================================
# FIELD / PLOT MANAGEMENT
# ==========================================

@app.route('/fields', methods=['GET', 'POST'])
@login_required
def fields():
    user_id = session['user_id']

    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        area = request.form.get('area')
        soil_type = request.form.get('soil_type', '').strip() or None
        location_text = request.form.get('location_text', '').strip() or None
        notes = request.form.get('notes', '').strip() or None

        if not name:
            flash("Field name is required.", "danger")
        else:
            try:
                area_val = float(area) if area else None
                db_manager.add_field(user_id, name, area_val, soil_type, location_text, notes)
                flash(f"Field '{name}' created.", "success")
            except ValueError:
                flash("Area must be a number.", "danger")

        return redirect(url_for('fields'))

    user_fields = db_manager.get_user_fields(user_id)
    # Attach a quick profit/loss + calendar count to each field for the list view
    for f in user_fields:
        summary = db_manager.get_field_summary(f['id'], user_id)
        f['calendar_count'] = len(summary['calendars'])
        f['net_profit'] = summary['net_profit']

    return render_template('fields.html', fields=user_fields)

@app.route('/fields/<int:field_id>')
@login_required
def field_detail(field_id):
    user_id = session['user_id']
    field = db_manager.get_field_by_id(field_id, user_id)
    if not field:
        flash("Field not found.", "danger")
        return redirect(url_for('fields'))

    summary = db_manager.get_field_summary(field_id, user_id)
    return render_template('field_detail.html', field=field, summary=summary)

@app.route('/fields/<int:field_id>/delete', methods=['POST'])
@login_required
def field_delete(field_id):
    db_manager.delete_field(field_id, session['user_id'])
    flash("Field removed. Any linked calendars or ledger entries are kept, just unassigned.", "info")
    return redirect(url_for('fields'))

@app.route('/weather', methods=['GET', 'POST'])
@login_required
def weather_analysis():
    location = "Delhi"
    lat = lon = None
    if request.method == 'POST':
        location = request.form.get('location', 'Delhi').strip()[:80] or 'Delhi'
        lat = request.form.get('lat', type=float)
        lon = request.form.get('lon', type=float)
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            lat = lon = None

    weather = get_weather_data(location, lat, lon)
    if lat is not None and not weather.get('error'):
        weather['city'] = location
    if weather.get('error'):
        flash(weather['error'], "warning")
        location = "Delhi"
        weather = get_weather_data(location)
        if weather.get('error'):
            weather = _weather_unavailable(location)
    actions = None
    if weather.get('source') == 'live' and weather.get('lat') is not None:
        actions = farm_alerts(weather['lat'], weather['lon'], current_lang())
    return render_template('weather.html', weather=weather, location=location, actions=actions)

@app.route('/system-status')
@login_required
@limiter.limit("10 per minute")
def system_status():
    from system_check import run_checks
    return render_template('system_status.html', checks=run_checks(), checked_at=datetime.now())

@app.route('/chatbot')
@login_required
def chatbot():
    return render_template('chatbot.html')

@app.route('/history')
@login_required
def history():
    user_id = session['user_id']
    logs = db_manager.get_user_history(user_id)
    return render_template('history.html', logs=logs, feedback=db_manager.user_feedback(user_id),
                           ratable={'Crop Recommendation', 'Yield Prediction', 'Disease Prediction',
                                    'Fertilizer Recommendation', 'Price Prediction', 'Crop Profit'})

# ==========================================
# REST API CHATBOT ENDPOINT
# ==========================================

@app.route('/api/chatbot', methods=['POST'])
@limiter.limit("30 per hour")
@login_required
def api_chatbot():
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({'response': 'Invalid request parameters.'}), 400
        
    lang = current_lang()
    question = str(data['message'])[:1000]
    response = get_chatbot_response(i18n.to_english(question) if lang != 'en' else question)
    if lang != 'en':
        response = '\n'.join(i18n.translate_many(response.split('\n'), lang))
    return jsonify({'response': response})

@app.route('/api/price-trends/<crop>')
@login_required
def api_price_trends(crop):
    try:
        outlook = price_outlook(crop)
        if outlook:
            rows = outlook['outlook']
            return jsonify({'crop': crop.capitalize(), 'source': 'real', 'basis': outlook['basis'],
                            'history_labels': outlook['history_labels'], 'history_values': outlook['history_values'],
                            'forecast_labels': [r['label'] for r in rows], 'forecast_values': [r['price'] for r in rows],
                            'current_price': outlook['latest_price']})
        trends = get_crop_price_trends(crop)
        trends['source'] = 'estimate'
        return jsonify(trends)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==========================================
# ADVANCED SYSTEM APIS & PUBLIC VERIFICATION
# ==========================================

# ---------- Location search + real climate/soil lookups ----------

_LOCATION_CACHE = {}
_LOCATION_CACHE_TTL = 6 * 3600
_PLACE_KINDS = {
    'state': 'State', 'county': 'District', 'city': 'City', 'town': 'Town',
    'village': 'Village', 'hamlet': 'Hamlet',
    'suburb': 'Area', 'district': 'Area', 'borough': 'Area', 'neighbourhood': 'Area',
}


def _cache_get(key):
    hit = _LOCATION_CACHE.get(key)
    if hit and time.time() - hit[0] < _LOCATION_CACHE_TTL:
        return hit[1]
    return None


def _cache_put(key, value):
    if len(_LOCATION_CACHE) > 2000:
        _LOCATION_CACHE.clear()
    _LOCATION_CACHE[key] = (time.time(), value)
    return value


_NOMINATIM_KINDS = {'city': 'City', 'town': 'Town', 'village': 'Village', 'hamlet': 'Hamlet',
                    'state_district': 'District', 'county': 'Area', 'municipality': 'Area', 'suburb': 'Area'}
_nominatim_lock = threading.Lock()
_nominatim_last = [0.0]


def _search_places_local_script(q):
    """A place typed in Devanagari, Kannada, Tamil, ... script. Photon only indexes Latin
    names, so this asks OpenStreetMap's Nominatim, which also knows the local-script names
    and returns the English one. Nominatim allows one request a second and no
    search-as-you-type, so the browser only calls this when the farmer presses Enter."""
    with _nominatim_lock:
        wait = 1.0 - (time.time() - _nominatim_last[0])
        if wait > 0:
            time.sleep(wait)
        _nominatim_last[0] = time.time()
        r = requests.get('https://nominatim.openstreetmap.org/search',
                         params={'q': q, 'countrycodes': 'in', 'format': 'jsonv2', 'addressdetails': 1,
                                 'limit': 10, 'accept-language': 'en'},
                         headers={'User-Agent': 'AgriSmartAI/1.0 (+farm advisory app)'}, timeout=8)
    r.raise_for_status()
    found = []
    for p in r.json():
        kind = _NOMINATIM_KINDS.get(p.get('addresstype'))
        if not kind or not p.get('name'):
            continue
        a = p.get('address', {})
        found.append({'name': p['name'], 'kind': kind, 'state': a.get('state', ''),
                      'district': (a.get('state_district') or a.get('county', '')) if kind != 'District' else '',
                      'lat': round(float(p['lat']), 5), 'lng': round(float(p['lon']), 5)})
    return found


def _search_places(q):
    """Type-ahead place search restricted to India. Photon (OpenStreetMap)
    first; OpenWeatherMap geocoding as a fallback. Prefix matches come first,
    then everything alphabetically, so the list reads like a directory.
    Names typed in an Indian script go to Nominatim instead (see above)."""
    cached = _cache_get(('places', q.lower()))
    if cached is not None:
        return cached

    if not re.search('[A-Za-z]', q):
        try:
            results = _search_places_local_script(q)
        except (requests.exceptions.RequestException, ValueError, KeyError):
            results = []
        if results:
            _cache_put(('places', q.lower()), results)
        return results

    found = []
    try:
        r = requests.get('https://photon.komoot.io/api/',
                         params={'q': q, 'limit': 40, 'bbox': '68,6,98,36', 'lang': 'en'},
                         headers={'User-Agent': 'AgriSmartAI/1.0'}, timeout=6)
        r.raise_for_status()
        for f in r.json().get('features', []):
            props = f.get('properties', {})
            kind = _PLACE_KINDS.get(props.get('type'))
            if props.get('countrycode') != 'IN' or not props.get('name') or not kind:
                continue
            lng, lat = f['geometry']['coordinates']
            found.append({'name': props['name'], 'kind': kind, 'state': props.get('state', ''),
                          'district': props.get('county', '') if kind != 'District' else '',
                          'lat': round(lat, 5), 'lng': round(lng, 5)})
    except (requests.exceptions.RequestException, ValueError, KeyError):
        key = Config.OPENWEATHER_API_KEY
        if key:
            try:
                r = requests.get('https://api.openweathermap.org/geo/1.0/direct',
                                 params={'q': f'{q},IN', 'limit': 5, 'appid': key}, timeout=6)
                if r.status_code == 200:
                    for g in r.json():
                        found.append({'name': g['name'], 'kind': 'Place', 'state': g.get('state', ''),
                                      'district': '', 'lat': round(g['lat'], 5), 'lng': round(g['lon'], 5)})
            except (requests.exceptions.RequestException, ValueError, KeyError):
                pass

    seen, unique = set(), []
    for item in found:
        sig = (item['name'].lower(), item['state'].lower(), item['kind'] == 'District')
        if sig not in seen:
            seen.add(sig)
            unique.append(item)

    # Keep the 10 most relevant (prefix matches first, then the geocoder's own
    # importance order), and only then sort those alphabetically for display.
    ql = q.lower()
    ranked = sorted(enumerate(unique), key=lambda p: (not p[1]['name'].lower().startswith(ql), p[0]))
    results = sorted((item for _, item in ranked[:10]), key=lambda i: (i['name'].lower(), i['state'].lower()))
    if results:
        _cache_put(('places', ql), results)
    return results


@app.route('/api/places')
@limiter.limit("60 per minute")
@login_required
def api_places():
    q = re.sub(r'\s+', ' ', request.args.get('q', '')).strip()[:60]
    if len(q) < 2:
        return jsonify({'results': []})
    return jsonify({'results': _search_places(q)})


def _location_climate(lat, lng):
    """Real climate for a point from Open-Meteo's ERA5 archive: temperature and
    humidity averaged over the last 12 months, rainfall as the mean monthly
    total across the 6 wettest months (the scale the crop dataset uses --
    rice 150-300 mm, maize 60-110 mm -- which annual totals would not match)."""
    key = ('climate', round(lat, 2), round(lng, 2))
    cached = _cache_get(key)
    if cached is not None:
        return cached
    from datetime import timedelta, date
    end = date.today() - timedelta(days=7)
    start = end - timedelta(days=364)
    r = requests.get('https://archive-api.open-meteo.com/v1/archive', params={
        'latitude': lat, 'longitude': lng, 'start_date': start.isoformat(), 'end_date': end.isoformat(),
        'daily': 'precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean', 'timezone': 'auto'}, timeout=12)
    r.raise_for_status()
    daily = r.json()['daily']
    temps = [t for t in daily['temperature_2m_mean'] if t is not None]
    hums = [h for h in daily['relative_humidity_2m_mean'] if h is not None]
    monthly = {}
    for day, mm in zip(daily['time'], daily['precipitation_sum']):
        if mm is not None:
            monthly[day[:7]] = monthly.get(day[:7], 0.0) + mm
    wettest = sorted(monthly.values(), reverse=True)[:6]
    if not temps or not hums or not wettest:
        raise ValueError('incomplete climate record')
    return _cache_put(key, {
        'temperature': round(sum(temps) / len(temps), 1),
        'humidity': round(sum(hums) / len(hums)),
        'rainfall': round(sum(wettest) / len(wettest), 1),
        'period': f'{start:%b %Y} to {end:%b %Y}',
    })


@app.route('/api/soil-grids')
@limiter.limit("30 per minute")
@login_required
def api_soil_grids():
    lat = request.args.get('lat', type=float)
    lng = request.args.get('lng', type=float)
    if lat is None or lng is None or not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return jsonify({'error': 'Missing or invalid lat/lng parameters'}), 400
    try:
        return jsonify(_location_climate(lat, lng))
    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        print(f"Climate lookup failed: {e}")
        return jsonify({'error': 'Real climate data is unavailable right now. Enter the values manually.'}), 503


@app.route('/api/soil-ph')
@limiter.limit("20 per minute")
@login_required
def api_soil_ph():
    """Measured topsoil pH from ISRIC SoilGrids (250 m global model). Their public
    server is often slow, so the browser calls this separately and tolerates failure."""
    lat = request.args.get('lat', type=float)
    lng = request.args.get('lng', type=float)
    if lat is None or lng is None or not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return jsonify({'error': 'Missing or invalid lat/lng parameters'}), 400
    key = ('ph', round(lat, 3), round(lng, 3))
    cached = _cache_get(key)
    if cached is not None:
        return jsonify(cached)
    try:
        r = requests.get('https://rest.isric.org/soilgrids/v2.0/properties/query',
                         params=[('lon', lng), ('lat', lat), ('property', 'phh2o'),
                                 ('depth', '0-5cm'), ('depth', '5-15cm'), ('value', 'mean')], timeout=10)
        r.raise_for_status()
        vals = []
        for layer in r.json()['properties']['layers']:
            for d in layer['depths']:
                v = d['values'].get('mean')
                if v is not None:
                    vals.append(v / 10.0)
        if not vals:
            return jsonify({'error': 'No soil pH record for this exact spot.'}), 404
        return jsonify(_cache_put(key, {'ph': round(sum(vals) / len(vals), 1)}))
    except (requests.exceptions.RequestException, ValueError, KeyError):
        return jsonify({'error': 'Soil pH service is slow or unavailable.'}), 503


@app.route('/api/soil-report-ocr', methods=['POST'])
@limiter.limit("20 per hour")
@login_required
def api_soil_report_ocr():
    if 'soil_image' not in request.files:
        return jsonify({'error': 'No image uploaded.'}), 400

    file = request.files['soil_image']
    if file.filename == '':
        return jsonify({'error': 'No image selected.'}), 400

    image_bytes = file.read()
    if len(image_bytes) == 0:
        return jsonify({'error': 'Uploaded file was empty.'}), 400
    if len(image_bytes) > 8 * 1024 * 1024:
        return jsonify({'error': 'Image is too large (max 8MB).'}), 400

    mime_type = file.mimetype or 'image/jpeg'
    result = extract_soil_values_from_image(image_bytes, mime_type)
    return jsonify(result)

@app.route('/api/disease-heatmap')
@login_required
def api_disease_heatmap():
    try:
        outbreaks = db_manager.get_disease_outbreaks(current_user_id=session['user_id'])
        return jsonify(outbreaks)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/disease-report/<int:prediction_id>/verify', methods=['POST'])
@login_required
def api_verify_disease_report(prediction_id):
    user_id = session['user_id']
    data = request.get_json(silent=True) or {}
    vote = data.get('vote')

    if vote not in ('confirm', 'dispute'):
        return jsonify({'error': "vote must be 'confirm' or 'dispute'"}), 400

    owner_id = db_manager.get_prediction_owner(prediction_id)
    if owner_id is None:
        return jsonify({'error': 'Report not found'}), 404
    if owner_id == user_id:
        return jsonify({'error': "You can't verify your own report"}), 403

    db_manager.cast_disease_verification(prediction_id, user_id, vote)
    counts = db_manager.get_verification_counts(prediction_id)
    return jsonify({'success': True, 'confirms': counts['confirm'], 'disputes': counts['dispute'], 'user_vote': vote})

@app.route('/verify/<uuid>')
def verify_report(uuid):
    pred = db_manager.get_prediction_by_uuid(uuid)
    if not pred:
        return render_template('verify.html', error="Invalid verification code or report does not exist.")

    # This page is public (no login required, meant for a bank/insurer scanning
    # the report's QR code) -- mask the report owner's email before it ever
    # reaches the template so it's never sent to an anonymous visitor.
    if pred.get('email'):
        local, _, domain = pred['email'].partition('@')
        masked = (local[0] + '***') if local else '***'
        pred['email'] = f"{masked}@{domain}" if domain else masked

    return render_template('verify.html', pred=pred)


# ==========================================
# LANGUAGE & AUDIO VOICE ROUTING
# ==========================================

@app.route('/change-language/<lang>')
def change_language(lang):
    if lang in i18n.LANGUAGES:
        session['lang'] = lang
        if session.get('user_id'):
            db_manager.update_user_language(session['user_id'], lang)
    return redirect(request.referrer or url_for('dashboard'))


@app.route('/api/speak', methods=['POST'])
@limiter.limit("20 per minute")
def api_speak():
    """Read text aloud in the farmer's language (Google text-to-speech). English text is
    translated first, so a Marathi farmer hears Marathi, not English in a Marathi accent."""
    data = request.get_json(silent=True) or {}
    text = ' '.join(str(data.get('text', '')).split())[:1500]
    lang = data.get('lang') if data.get('lang') in i18n.LANGUAGES else current_lang()
    if not text:
        return jsonify({'error': 'Nothing to read aloud.'}), 400
    if lang != 'en':
        text = i18n.translate(text, lang)
    try:
        return send_file(i18n.speech_mp3(text, lang), mimetype='audio/mpeg')
    except Exception as e:
        print(f"TTS Error: {e}")
        return jsonify({'error': 'Voice is not available right now. Please try again.'}), 503

# ==========================================
# ADVANCED PLATFORM DECISION ENGINES
# ==========================================

SOIL_ALERT_CATEGORIES = {'Nutrient Deficiency', 'Soil Acidification'}


def build_user_alerts(user, lang='en'):
    """A farmer's current alerts: weather actions from the REAL forecast at their saved farm,
    disease-favouring weather for their crops, disease reports from farmers nearby,
    plus soil alerts from their own latest soil inputs. Nothing comes from default values.
    Returns (alerts, farm_weather_result_or_None)."""
    alerts, weather = [], None
    if user and user.get('farm_lat') is not None:
        weather = user_farm_alerts(user, lang)
        alerts += as_dashboard_alerts(weather)
    latest = db_manager.get_latest_crop_prediction(user['id']) if user else None
    if latest and latest.get('inputs'):
        i = latest['inputs']
        soil = generate_smart_alerts(i.get('N', 80), i.get('P', 45), i.get('K', 40), i.get('ph', 6.5), 25, 60, 100)
        soil = [a for a in soil if a['category'] in SOIL_ALERT_CATEGORIES]
        if lang != 'en':
            texts = i18n.translate_many([t for a in soil for t in (a['category'], a['message'])], lang)
            for n, a in enumerate(soil):
                a['category'], a['message'] = texts[2 * n], texts[2 * n + 1]
        alerts += soil
    return alerts, weather


def generate_smart_alerts(n, p, k, ph, temp, humidity, rainfall):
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
        
    return alerts

# ==========================================================
# WEATHER API INTEGRATION & SIMULATOR
# ==========================================

def _weather_unavailable(city):
    return {'city': city, 'temp': '--', 'humidity': '--', 'wind_speed': '--',
            'description': 'Live weather is temporarily unavailable', 'icon': '03d',
            'rain_prediction': 'Unavailable', 'alert': 'Weather data could not be loaded. Please try again shortly.',
            'source': 'unavailable'}


def _weather_query_candidates(city):
    """Name variants to try against OpenWeatherMap, most specific first.
    Farmers type districts ("Satara district", "Pune Maharashtra") that the
    API's city list doesn't contain verbatim."""
    cleaned = re.sub(r'(district|dist|taluka|tehsil|zila|city)', ' ', city, flags=re.I)
    cleaned = re.sub(r'[^\w\s\-\.]', ' ', cleaned, flags=re.UNICODE).strip()
    words = cleaned.split()
    candidates = []
    for n in range(len(words), 0, -1):
        name = ' '.join(words[:n])
        candidates += [f"{name},IN", name]
    seen, ordered = set(), []
    for c in candidates:
        if c.lower() not in seen:
            seen.add(c.lower())
            ordered.append(c)
    return ordered


def get_weather_data(city, lat=None, lon=None):
    """
    Live weather from OpenWeatherMap. Returns a dict with source='live'.
    With a key configured but no matching place, returns {'error': ...} rather
    than invented numbers. Only with NO key at all does it fall back to the
    labelled source='simulated' generator below.
    """
    api_key = Config.OPENWEATHER_API_KEY
    if api_key:
        api_failed = False
        queries = [{'q': c} for c in _weather_query_candidates(city)]
        if lat is not None and lon is not None:
            queries.insert(0, {'lat': lat, 'lon': lon})
        for query in queries:
            try:
                res = requests.get(
                    "https://api.openweathermap.org/data/2.5/weather",
                    params={**query, 'appid': api_key, 'units': 'metric'}, timeout=6)
            except requests.exceptions.RequestException as e:
                print(f"Weather API request failed: {e}")
                api_failed = True
                break
            if res.status_code == 404:
                continue
            if res.status_code != 200:
                print(f"Weather API returned {res.status_code}: {res.text[:120]}")
                api_failed = True
                break

            data = res.json()
            temp = data['main']['temp']
            humidity = data['main']['humidity']
            rain_forecast = "Low probability of precipitation"
            try:
                f_res = requests.get(
                    "https://api.openweathermap.org/data/2.5/forecast",
                    params={**query, 'appid': api_key, 'units': 'metric'}, timeout=6)
                if f_res.status_code == 200:
                    for item in f_res.json().get('list', [])[:8]:
                        pop = item.get('pop', 0)
                        wet = any(w.get('main', '').lower() in ('rain', 'drizzle', 'thunderstorm')
                                  for w in item.get('weather', []))
                        if wet or pop >= 0.5:
                            when = datetime.fromtimestamp(item['dt']).strftime('%a %I %p')
                            rain_forecast = f"Rain likely around {when} ({int(pop * 100)}% chance)"
                            break
            except requests.exceptions.RequestException:
                pass

            alert = "No severe weather alerts active in this area."
            if temp >= 38:
                alert = f"HEAT WARNING: {temp}°C recorded. Protect crops from peak sunlight and irrigate at dawn or dusk."
            elif humidity > 85 and temp > 28:
                alert = "FUNGI ALERT: High heat and humidity increase leaf blight risk. Treat crops protectively."

            return {
                'city': data['name'],
                'temp': temp,
                'humidity': humidity,
                'wind_speed': round(data['wind']['speed'] * 3.6, 1),
                'description': data['weather'][0]['description'].capitalize(),
                'icon': data['weather'][0]['icon'],
                'rain_prediction': rain_forecast,
                'alert': alert,
                'source': 'live',
                'lat': data.get('coord', {}).get('lat'),
                'lon': data.get('coord', {}).get('lon'),
            }

        if api_failed:
            return {'error': "The live weather service didn't respond. Please try again in a moment."}
        return {'error': f"No weather station found for “{city}”. Try the nearest city or town name (for example Pune, Nashik, Ludhiana)."}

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
        'alert': alert,
        'source': 'simulated'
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

    elif mod == 'Insurance Estimate':
        story.append(Paragraph(f"<b>Scheme:</b> Pradhan Mantri Fasal Bima Yojana (PMFBY) — {out.get('category')}", bold_style))
        story.append(Paragraph(f"<b>Estimated Sum Insured:</b> ₹{out.get('sum_insured')} (₹{out.get('sum_insured_per_ha')} / hectare)", body_style))
        story.append(Paragraph(f"<b>Farmer's Premium Share:</b> ₹{out.get('farmer_premium')} ({out.get('farmer_premium_rate_pct')}% of sum insured)", body_style))
        story.append(Paragraph(f"<b>Total Actuarial Premium:</b> ₹{out.get('actuarial_premium')} ({out.get('actuarial_premium_rate_pct')}% estimated)", body_style))
        story.append(Paragraph(f"<b>Government Subsidy Covered:</b> ₹{out.get('government_subsidy')} ({out.get('subsidy_pct_of_actuarial')}% of actuarial premium)", body_style))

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
    # Only used for local development (`python app.py`). A real deployment
    # runs this file under gunicorn/waitress instead, which imports `app`
    # directly and never executes this block -- see DEPLOY.md.
    app.run(debug=Config.DEBUG)
