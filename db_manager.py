import os
import sqlite3
import json
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

DATABASE_PATH = os.path.join(os.path.dirname(__file__), 'agri_system.db')

def get_db_connection():
    """Create and return a database connection, configured for dict-like rows."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

import uuid

def init_db():
    """Initialize SQLite database tables if they do not exist, and run migrations."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Users Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 2. Prediction History Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            module_name TEXT NOT NULL,
            inputs TEXT NOT NULL,       -- JSON string containing inputs
            outputs TEXT NOT NULL,      -- JSON string containing outputs
            latitude REAL,
            longitude REAL,
            verification_uuid TEXT UNIQUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')
    
    # Run migration checks for existing databases
    cursor.execute("PRAGMA table_info(prediction_history)")
    columns = [row['name'] for row in cursor.fetchall()]
    
    if 'latitude' not in columns:
        cursor.execute("ALTER TABLE prediction_history ADD COLUMN latitude REAL")
        print("Migrated database: added latitude column.")
    if 'longitude' not in columns:
        cursor.execute("ALTER TABLE prediction_history ADD COLUMN longitude REAL")
        print("Migrated database: added longitude column.")
    if 'verification_uuid' not in columns:
        cursor.execute("ALTER TABLE prediction_history ADD COLUMN verification_uuid TEXT")
        print("Migrated database: added verification_uuid column.")
        
    # Create AgriSense AI extended tables
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS weather_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            city TEXT NOT NULL,
            temp REAL NOT NULL,
            humidity INTEGER NOT NULL,
            wind_speed REAL NOT NULL,
            rain_prediction TEXT,
            alert TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS disease_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            disease_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            severity REAL NOT NULL,
            affected_area REAL NOT NULL,
            image_file TEXT NOT NULL,
            mask_file TEXT,
            FOREIGN KEY (prediction_id) REFERENCES prediction_history (id) ON DELETE CASCADE
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS yield_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            crop TEXT NOT NULL,
            area REAL NOT NULL,
            predicted_yield REAL NOT NULL,
            expected_production REAL NOT NULL,
            yield_potential_score INTEGER NOT NULL,
            suggestions TEXT,
            FOREIGN KEY (prediction_id) REFERENCES prediction_history (id) ON DELETE CASCADE
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS price_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            crop TEXT NOT NULL,
            price_today REAL NOT NULL,
            price_7d REAL NOT NULL,
            price_30d REAL NOT NULL,
            best_selling_time TEXT,
            profit_prediction REAL,
            FOREIGN KEY (prediction_id) REFERENCES prediction_history (id) ON DELETE CASCADE
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            alert_type TEXT NOT NULL,
            alert_message TEXT NOT NULL,
            severity TEXT NOT NULL,
            is_active INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            message TEXT NOT NULL,
            response TEXT NOT NULL,
            lang TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')
    
    conn.commit()
    conn.close()
    print("SQLite database tables initialized and migrated successfully.")

# ==========================================
# USER AUTHENTICATION FUNCTIONS
# ==========================================

def register_user(username, email, password):
    """Register a new user, hashing their password. Returns User ID or None if failed."""
    password_hash = generate_password_hash(password)
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute(
            'INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
            (username.strip(), email.strip().lower(), password_hash)
        )
        conn.commit()
        user_id = cursor.lastrowid
        return user_id
    except sqlite3.IntegrityError as e:
        print(f"Registration Integrity Error: {e}")
        return None
    finally:
        conn.close()

def authenticate_user(username_or_email, password):
    """Authenticate a user. Returns the user row dictionary if successful, else None."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check by username or email
    cursor.execute(
        'SELECT * FROM users WHERE username = ? OR email = ?',
        (username_or_email.strip(), username_or_email.strip().lower())
    )
    user = cursor.fetchone()
    conn.close()
    
    if user and check_password_hash(user['password_hash'], password):
        return dict(user)
    return None

def get_user_by_id(user_id):
    """Retrieve user details by user ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT id, username, email, created_at FROM users WHERE id = ?', (user_id,))
    user = cursor.fetchone()
    conn.close()
    return dict(user) if user else None


# ==========================================
# PREDICTION LOGGING & ANALYTICS FUNCTIONS
# ==========================================

def add_prediction(user_id, module_name, inputs_dict, outputs_dict, latitude=None, longitude=None):
    """Log a completed prediction module run in the database with coordinates and verification UUID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    inputs_json = json.dumps(inputs_dict)
    outputs_json = json.dumps(outputs_dict)
    verification_uuid = str(uuid.uuid4())
    
    cursor.execute(
        '''INSERT INTO prediction_history 
           (user_id, module_name, inputs, outputs, latitude, longitude, verification_uuid) 
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (user_id, module_name, inputs_json, outputs_json, latitude, longitude, verification_uuid)
    )
    conn.commit()
    prediction_id = cursor.lastrowid
    conn.close()
    return prediction_id, verification_uuid

def get_user_history(user_id, limit=50):
    """Fetch prediction history for a user, automatically parsing JSON structures."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM prediction_history WHERE user_id = ? ORDER BY created_at DESC LIMIT ?',
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for r in rows:
        history.append({
            'id': r['id'],
            'module_name': r['module_name'],
            'inputs': json.loads(r['inputs']),
            'outputs': json.loads(r['outputs']),
            'latitude': r['latitude'],
            'longitude': r['longitude'],
            'verification_uuid': r['verification_uuid'],
            'created_at': r['created_at']
        })
    return history

def get_prediction_by_id(prediction_id, user_id):
    """Retrieve a single prediction event by ID and verify user_id ownership."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM prediction_history WHERE id = ? AND user_id = ?',
        (prediction_id, user_id)
    )
    r = cursor.fetchone()
    conn.close()
    
    if r:
        return {
            'id': r['id'],
            'module_name': r['module_name'],
            'inputs': json.loads(r['inputs']),
            'outputs': json.loads(r['outputs']),
            'latitude': r['latitude'],
            'longitude': r['longitude'],
            'verification_uuid': r['verification_uuid'],
            'created_at': r['created_at']
        }
    return None

def get_prediction_by_uuid(verification_uuid):
    """Retrieve a prediction report publicly (no login required, used for verification QR scanning)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''SELECT p.*, u.username, u.email 
           FROM prediction_history p 
           JOIN users u ON p.user_id = u.id 
           WHERE p.verification_uuid = ?''',
        (verification_uuid,)
    )
    r = cursor.fetchone()
    conn.close()
    
    if r:
        return {
            'id': r['id'],
            'module_name': r['module_name'],
            'inputs': json.loads(r['inputs']),
            'outputs': json.loads(r['outputs']),
            'latitude': r['latitude'],
            'longitude': r['longitude'],
            'verification_uuid': r['verification_uuid'],
            'created_at': r['created_at'],
            'username': r['username'],
            'email': r['email']
        }
    return None

def get_disease_outbreaks():
    """Retrieve all disease prediction coordinates for the community heatmap."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''SELECT latitude, longitude, outputs, created_at 
           FROM prediction_history 
           WHERE module_name = 'Disease Prediction' 
             AND latitude IS NOT NULL 
             AND longitude IS NOT NULL'''
    )
    rows = cursor.fetchall()
    conn.close()
    
    outbreaks = []
    for r in rows:
        try:
            outputs = json.loads(r['outputs'])
            outbreaks.append({
                'lat': r['latitude'],
                'lng': r['longitude'],
                'disease': outputs.get('disease', 'Unknown Disease'),
                'confidence': outputs.get('confidence', 0.0),
                'status': outputs.get('status', 'Infected'),
                'created_at': r['created_at']
            })
        except Exception:
            pass
    return outbreaks

def delete_prediction_by_id(prediction_id, user_id):
    """Delete a specific prediction entry."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM prediction_history WHERE id = ? AND user_id = ?', (prediction_id, user_id))
    conn.commit()
    conn.close()

def get_dashboard_statistics(user_id):
    """
    Compile aggregates for dashboard charts:
    1. Count of runs per module (Pie/Doughnut Chart)
    2. Leaf Disease statistics (Bar Chart of diseases detected)
    3. Yield trends (predicted yields per crop)
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Module execution counts
    cursor.execute('''
        SELECT module_name, COUNT(*) as count 
        FROM prediction_history 
        WHERE user_id = ? 
        GROUP BY module_name
    ''', (user_id,))
    module_counts = {row['module_name']: row['count'] for row in cursor.fetchall()}
    
    # 2. Disease detections
    cursor.execute('''
        SELECT inputs, outputs 
        FROM prediction_history 
        WHERE user_id = ? AND module_name = 'Disease Prediction'
    ''', (user_id,))
    disease_rows = cursor.fetchall()
    
    disease_counts = {}
    for r in disease_rows:
        try:
            outputs = json.loads(r['outputs'])
            disease_name = outputs.get('disease', 'Unknown')
            disease_counts[disease_name] = disease_counts.get(disease_name, 0) + 1
        except Exception:
            pass
            
    # 3. Yield Predictions by Crop
    cursor.execute('''
        SELECT inputs, outputs 
        FROM prediction_history 
        WHERE user_id = ? AND module_name = 'Yield Prediction'
        ORDER BY created_at DESC LIMIT 10
    ''', (user_id,))
    yield_rows = cursor.fetchall()
    
    yield_trends = []
    for r in yield_rows:
        try:
            inputs = json.loads(r['inputs'])
            outputs = json.loads(r['outputs'])
            yield_trends.append({
                'crop': inputs.get('crop', 'Unknown'),
                'yield_per_hectare': outputs.get('yield_per_hectare', 0),
                'area': inputs.get('area', 1)
            })
        except Exception:
            pass
            
    conn.close()
    
    return {
        'module_counts': module_counts,
        'disease_counts': disease_counts,
        'yield_trends': yield_trends
    }

def add_weather_history(user_id, city, temp, humidity, wind_speed, rain_prediction, alert):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO weather_history (user_id, city, temp, humidity, wind_speed, rain_prediction, alert)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (user_id, city, temp, humidity, wind_speed, rain_prediction, alert)
    )
    conn.commit()
    conn.close()

def add_disease_report(prediction_id, disease_name, confidence, severity, affected_area, image_file, mask_file):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO disease_reports (prediction_id, disease_name, confidence, severity, affected_area, image_file, mask_file)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (prediction_id, disease_name, confidence, severity, affected_area, image_file, mask_file)
    )
    conn.commit()
    conn.close()

def add_yield_report(prediction_id, crop, area, predicted_yield, expected_production, yield_potential_score, suggestions):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO yield_reports (prediction_id, crop, area, predicted_yield, expected_production, yield_potential_score, suggestions)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (prediction_id, crop, area, predicted_yield, expected_production, yield_potential_score, suggestions)
    )
    conn.commit()
    conn.close()

def add_price_history(prediction_id, crop, price_today, price_7d, price_30d, best_selling_time, profit_prediction):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO price_history (prediction_id, crop, price_today, price_7d, price_30d, best_selling_time, profit_prediction)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (prediction_id, crop, price_today, price_7d, price_30d, best_selling_time, profit_prediction)
    )
    conn.commit()
    conn.close()

def add_alert(user_id, alert_type, alert_message, severity):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO alerts (user_id, alert_type, alert_message, severity)
           VALUES (?, ?, ?, ?)''',
        (user_id, alert_type, alert_message, severity)
    )
    conn.commit()
    conn.close()

def get_active_alerts(user_id, limit=10):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM alerts WHERE user_id = ? AND is_active = 1 ORDER BY created_at DESC LIMIT ?',
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def clear_alerts(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('UPDATE alerts SET is_active = 0 WHERE user_id = ?', (user_id,))
    conn.commit()
    conn.close()

def add_chat_history(user_id, message, response, lang):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO chat_history (user_id, message, response, lang)
           VALUES (?, ?, ?, ?)''',
        (user_id, message, response, lang)
    )
    conn.commit()
    conn.close()

def get_chat_history(user_id, limit=20):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM chat_history WHERE user_id = ? ORDER BY created_at ASC LIMIT ?',
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_latest_crop_prediction(user_id):
    """Fetch the most recent crop recommendation run inputs for dynamic dashboard rendering."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM prediction_history WHERE user_id = ? AND module_name = 'Crop Recommendation' ORDER BY created_at DESC LIMIT 1",
        (user_id,)
    )
    r = cursor.fetchone()
    conn.close()
    if r:
        return {
            'id': r['id'],
            'inputs': json.loads(r['inputs']),
            'outputs': json.loads(r['outputs']),
            'created_at': r['created_at']
        }
    return None
