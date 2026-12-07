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

    # Migration: SMS/WhatsApp alert notification preferences on users
    cursor.execute("PRAGMA table_info(users)")
    user_columns = [row['name'] for row in cursor.fetchall()]
    if 'phone_number' not in user_columns:
        cursor.execute("ALTER TABLE users ADD COLUMN phone_number TEXT")
        print("Migrated database: added phone_number column to users.")
    if 'alert_channel' not in user_columns:
        cursor.execute("ALTER TABLE users ADD COLUMN alert_channel TEXT DEFAULT 'none'")
        print("Migrated database: added alert_channel column to users.")
    # Farm location for real weather alerts
    for col, typ in (('farm_lat', 'REAL'), ('farm_lon', 'REAL'), ('farm_name', 'TEXT'), ('language', 'TEXT'), ('crops', 'TEXT')):
        if col not in user_columns:
            cursor.execute(f"ALTER TABLE users ADD COLUMN {col} {typ}")
            print(f"Migrated database: added {col} column to users.")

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

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS fields (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            area REAL,
            soil_type TEXT,
            location_text TEXT,
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS crop_calendars (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            crop TEXT NOT NULL,
            sowing_date TEXT NOT NULL,
            area REAL,
            label TEXT,
            field_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            FOREIGN KEY (field_id) REFERENCES fields (id) ON DELETE SET NULL
        )
    ''')

    # Migration: field_id may not exist on a crop_calendars table created before this feature
    cursor.execute("PRAGMA table_info(crop_calendars)")
    cal_columns = [row['name'] for row in cursor.fetchall()]
    if 'field_id' not in cal_columns:
        cursor.execute("ALTER TABLE crop_calendars ADD COLUMN field_id INTEGER REFERENCES fields(id)")
        print("Migrated database: added field_id column to crop_calendars.")

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS marketplace_listings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            crop TEXT NOT NULL,
            quantity_quintals REAL NOT NULL,
            price_per_quintal REAL NOT NULL,
            location_text TEXT NOT NULL,
            contact_phone TEXT NOT NULL,
            note TEXT,
            status TEXT NOT NULL DEFAULT 'active',   -- 'active' or 'sold'
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS disease_verifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            vote TEXT NOT NULL,            -- 'confirm' or 'dispute'
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(prediction_id, user_id),
            FOREIGN KEY (prediction_id) REFERENCES prediction_history (id) ON DELETE CASCADE,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS ledger_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            entry_type TEXT NOT NULL,      -- 'expense' or 'revenue'
            entry_date TEXT NOT NULL,
            crop TEXT,
            category TEXT NOT NULL,
            amount REAL NOT NULL,
            quantity REAL,
            note TEXT,
            field_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            FOREIGN KEY (field_id) REFERENCES fields (id) ON DELETE SET NULL
        )
    ''')

    # Migration: field_id may not exist on a ledger_entries table created before this feature
    cursor.execute("PRAGMA table_info(ledger_entries)")
    ledger_columns = [row['name'] for row in cursor.fetchall()]
    if 'field_id' not in ledger_columns:
        cursor.execute("ALTER TABLE ledger_entries ADD COLUMN field_id INTEGER REFERENCES fields(id)")
        print("Migrated database: added field_id column to ledger_entries.")

    # Farmers' own verdict on a result ("Was this correct?"), one per user per result.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prediction_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            prediction_id INTEGER NOT NULL,
            module_name TEXT NOT NULL,
            verdict TEXT NOT NULL,          -- 'yes', 'partly' or 'no'
            actual TEXT,                    -- what really happened, in the farmer's words
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (user_id, prediction_id),
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            FOREIGN KEY (prediction_id) REFERENCES prediction_history (id) ON DELETE CASCADE
        )
    ''')

    conn.commit()
    conn.close()


FEEDBACK_VERDICTS = ('yes', 'partly', 'no')


def save_feedback(user_id, prediction_id, verdict, actual=None):
    """Record or update a farmer's verdict on one of their own results.
    Returns the module name, or None if the result doesn't belong to this user."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT module_name FROM prediction_history WHERE id = ? AND user_id = ?', (prediction_id, user_id))
    row = cur.fetchone()
    if not row:
        conn.close()
        return None
    cur.execute('''INSERT INTO prediction_feedback (user_id, prediction_id, module_name, verdict, actual)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(user_id, prediction_id) DO UPDATE SET
                       verdict = excluded.verdict, actual = excluded.actual, updated_at = CURRENT_TIMESTAMP''',
                (user_id, prediction_id, row['module_name'], verdict, actual))
    conn.commit()
    conn.close()
    return row['module_name']


def user_feedback(user_id):
    """{prediction_id: {'verdict': ..., 'actual': ...}} for one farmer."""
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT prediction_id, verdict, actual FROM prediction_feedback WHERE user_id = ?', (user_id,))
    out = {r['prediction_id']: {'verdict': r['verdict'], 'actual': r['actual'] or ''} for r in cur.fetchall()}
    conn.close()
    return out


def feedback_summary(module_name=None):
    """{module: {'yes': n, 'partly': n, 'no': n, 'total': n}} across all farmers."""
    conn = get_db_connection()
    cur = conn.cursor()
    sql = 'SELECT module_name, verdict, COUNT(*) AS n FROM prediction_feedback'
    args = ()
    if module_name:
        sql += ' WHERE module_name = ?'
        args = (module_name,)
    cur.execute(sql + ' GROUP BY module_name, verdict', args)
    out = {}
    for r in cur.fetchall():
        m = out.setdefault(r['module_name'], {'yes': 0, 'partly': 0, 'no': 0, 'total': 0})
        m[r['verdict']] = r['n']
        m['total'] += r['n']
    conn.close()
    return out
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
    cursor.execute('SELECT id, username, email, created_at, phone_number, alert_channel, farm_lat, farm_lon, farm_name, language, crops '
                   'FROM users WHERE id = ?', (user_id,))
    user = cursor.fetchone()
    conn.close()
    return dict(user) if user else None

def update_notification_settings(user_id, phone_number, alert_channel):
    """Save a user's SMS/WhatsApp alert notification preferences."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'UPDATE users SET phone_number = ?, alert_channel = ? WHERE id = ?',
        (phone_number, alert_channel, user_id)
    )
    conn.commit()
    conn.close()


def update_farm_location(user_id, lat, lon, name):
    """Save (or clear, with None) the farm location used for weather alerts."""
    conn = get_db_connection()
    conn.execute('UPDATE users SET farm_lat = ?, farm_lon = ?, farm_name = ? WHERE id = ?', (lat, lon, name, user_id))
    conn.commit()
    conn.close()


def update_user_crops(user_id, crops):
    """The crops the farmer grows (comma-separated keys), for crop disease alerts."""
    conn = get_db_connection()
    conn.execute('UPDATE users SET crops = ? WHERE id = ?', (','.join(crops) or None, user_id))
    conn.commit()
    conn.close()


def user_crops(user):
    """List of crop keys from a user row (empty if none chosen)."""
    return [c for c in (user or {}).get('crops', '').split(',') if c] if user and user.get('crops') else []


def update_user_language(user_id, lang):
    """Remember the farmer's language, so phone alerts go out in it too."""
    conn = get_db_connection()
    conn.execute('UPDATE users SET language = ? WHERE id = ?', (lang, user_id))
    conn.commit()
    conn.close()


def users_with_phone_alerts():
    """Users who chose SMS/WhatsApp alerts and saved both a phone number and a farm location."""
    conn = get_db_connection()
    rows = conn.execute("SELECT id, username, phone_number, alert_channel, farm_lat, farm_lon, farm_name, language, crops FROM users "
                        "WHERE alert_channel IN ('sms', 'whatsapp') AND phone_number IS NOT NULL "
                        "AND farm_lat IS NOT NULL AND farm_lon IS NOT NULL").fetchall()
    conn.close()
    return [dict(r) for r in rows]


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

def get_disease_outbreaks(current_user_id=None):
    """
    Retrieve all disease prediction coordinates for the community heatmap,
    with community verification counts (confirm/dispute) and, if a viewing
    user is given, that user's own vote and whether they own the report.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''SELECT id, user_id, latitude, longitude, outputs, created_at
           FROM prediction_history
           WHERE module_name = 'Disease Prediction'
             AND latitude IS NOT NULL
             AND longitude IS NOT NULL'''
    )
    rows = cursor.fetchall()

    outbreaks = []
    for r in rows:
        try:
            outputs = json.loads(r['outputs'])

            cursor.execute(
                'SELECT vote, COUNT(*) as c FROM disease_verifications WHERE prediction_id = ? GROUP BY vote',
                (r['id'],)
            )
            counts = {'confirm': 0, 'dispute': 0}
            for vote_row in cursor.fetchall():
                counts[vote_row['vote']] = vote_row['c']

            user_vote = None
            if current_user_id:
                cursor.execute(
                    'SELECT vote FROM disease_verifications WHERE prediction_id = ? AND user_id = ?',
                    (r['id'], current_user_id)
                )
                uv = cursor.fetchone()
                user_vote = uv['vote'] if uv else None

            outbreaks.append({
                'prediction_id': r['id'],
                'lat': r['latitude'],
                'lng': r['longitude'],
                'disease': outputs.get('disease', 'Unknown Disease'),
                'confidence': outputs.get('confidence', 0.0),
                'status': outputs.get('status', 'Infected'),
                'created_at': r['created_at'],
                'confirms': counts['confirm'],
                'disputes': counts['dispute'],
                'user_vote': user_vote,
                'is_own_report': bool(current_user_id) and current_user_id == r['user_id']
            })
        except Exception:
            pass
    conn.close()
    return outbreaks

def get_prediction_owner(prediction_id):
    """Return the user_id that owns a prediction, or None if it doesn't exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT user_id FROM prediction_history WHERE id = ?', (prediction_id,))
    r = cursor.fetchone()
    conn.close()
    return r['user_id'] if r else None

def cast_disease_verification(prediction_id, user_id, vote):
    """Record (or change) a user's confirm/dispute vote on a disease report."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO disease_verifications (prediction_id, user_id, vote)
           VALUES (?, ?, ?)
           ON CONFLICT(prediction_id, user_id) DO UPDATE SET vote = excluded.vote, created_at = CURRENT_TIMESTAMP''',
        (prediction_id, user_id, vote)
    )
    conn.commit()
    conn.close()

def get_verification_counts(prediction_id):
    """Return {'confirm': n, 'dispute': n} for a single prediction."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT vote, COUNT(*) as c FROM disease_verifications WHERE prediction_id = ? GROUP BY vote',
        (prediction_id,)
    )
    counts = {'confirm': 0, 'dispute': 0}
    for row in cursor.fetchall():
        counts[row['vote']] = row['c']
    conn.close()
    return counts

def delete_prediction_by_id(prediction_id, user_id):
    """Delete a specific prediction entry."""
    conn = get_db_connection()
    cursor = conn.cursor()
    # Foreign-key cascades are off in this app's SQLite connections, so remove the
    # farmer's rating of this result explicitly.
    cursor.execute('DELETE FROM prediction_feedback WHERE prediction_id = ? AND user_id = ?', (prediction_id, user_id))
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

# ==========================================
# FIELD / PLOT MANAGEMENT FUNCTIONS
# ==========================================

def add_field(user_id, name, area=None, soil_type=None, location_text=None, notes=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO fields (user_id, name, area, soil_type, location_text, notes)
           VALUES (?, ?, ?, ?, ?, ?)''',
        (user_id, name, area, soil_type, location_text, notes)
    )
    conn.commit()
    field_id = cursor.lastrowid
    conn.close()
    return field_id

def get_user_fields(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM fields WHERE user_id = ? ORDER BY name', (user_id,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_field_by_id(field_id, user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM fields WHERE id = ? AND user_id = ?', (field_id, user_id))
    r = cursor.fetchone()
    conn.close()
    return dict(r) if r else None

def delete_field(field_id, user_id):
    """
    Delete a field. Calendars/ledger entries tagged to it fall back to
    unassigned (field_id NULL) -- they are not deleted. This is done with
    explicit UPDATEs rather than relying on the schema's ON DELETE SET NULL,
    because this app's connections never run PRAGMA foreign_keys = ON, so
    SQLite does not actually enforce declared foreign-key actions here.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('UPDATE crop_calendars SET field_id = NULL WHERE field_id = ? AND user_id = ?', (field_id, user_id))
    cursor.execute('UPDATE ledger_entries SET field_id = NULL WHERE field_id = ? AND user_id = ?', (field_id, user_id))
    cursor.execute('DELETE FROM fields WHERE id = ? AND user_id = ?', (field_id, user_id))
    conn.commit()
    conn.close()

def get_field_summary(field_id, user_id):
    """Roll up a field's linked crop calendars and ledger profit/loss."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        'SELECT * FROM crop_calendars WHERE field_id = ? AND user_id = ? ORDER BY sowing_date DESC',
        (field_id, user_id)
    )
    calendars = [dict(r) for r in cursor.fetchall()]

    cursor.execute(
        'SELECT * FROM ledger_entries WHERE field_id = ? AND user_id = ? ORDER BY entry_date DESC',
        (field_id, user_id)
    )
    entries = [dict(r) for r in cursor.fetchall()]
    conn.close()

    total_expense = sum(e['amount'] for e in entries if e['entry_type'] == 'expense')
    total_revenue = sum(e['amount'] for e in entries if e['entry_type'] == 'revenue')

    return {
        'calendars': calendars,
        'ledger_entries': entries,
        'total_expense': round(total_expense, 2),
        'total_revenue': round(total_revenue, 2),
        'net_profit': round(total_revenue - total_expense, 2)
    }


# ==========================================
# CROP CALENDAR FUNCTIONS
# ==========================================

def add_crop_calendar(user_id, crop, sowing_date, area=None, label=None, field_id=None):
    """Create a new crop calendar entry (sowing date anchors the growth-stage timeline)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO crop_calendars (user_id, crop, sowing_date, area, label, field_id)
           VALUES (?, ?, ?, ?, ?, ?)''',
        (user_id, crop, sowing_date, area, label, field_id)
    )
    conn.commit()
    calendar_id = cursor.lastrowid
    conn.close()
    return calendar_id

def get_user_calendars(user_id):
    """Fetch all crop calendar entries for a user, most recently created first."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM crop_calendars WHERE user_id = ? ORDER BY created_at DESC',
        (user_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_crop_calendar_by_id(calendar_id, user_id):
    """Retrieve a single crop calendar entry, scoped to its owner."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM crop_calendars WHERE id = ? AND user_id = ?',
        (calendar_id, user_id)
    )
    r = cursor.fetchone()
    conn.close()
    return dict(r) if r else None

def delete_crop_calendar(calendar_id, user_id):
    """Delete a crop calendar entry, scoped to its owner."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM crop_calendars WHERE id = ? AND user_id = ?', (calendar_id, user_id))
    conn.commit()
    conn.close()


# ==========================================
# EXPENSE & PROFIT LEDGER FUNCTIONS
# ==========================================

def add_ledger_entry(user_id, entry_type, entry_date, category, amount, crop=None, quantity=None, note=None, field_id=None):
    """Log an expense or revenue entry. entry_type must be 'expense' or 'revenue'."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO ledger_entries (user_id, entry_type, entry_date, crop, category, amount, quantity, note, field_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
        (user_id, entry_type, entry_date, crop, category, amount, quantity, note, field_id)
    )
    conn.commit()
    entry_id = cursor.lastrowid
    conn.close()
    return entry_id

def get_ledger_entries(user_id, limit=200):
    """Fetch all ledger entries for a user, most recent first."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM ledger_entries WHERE user_id = ? ORDER BY entry_date DESC, id DESC LIMIT ?',
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def delete_ledger_entry(entry_id, user_id):
    """Delete a ledger entry, scoped to its owner."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM ledger_entries WHERE id = ? AND user_id = ?', (entry_id, user_id))
    conn.commit()
    conn.close()

def get_ledger_summary(user_id):
    """
    Compile ledger totals: overall expense/revenue/net profit, expense
    breakdown by category, and a per-crop profit/loss table.
    """
    entries = get_ledger_entries(user_id, limit=100000)

    total_expense = 0.0
    total_revenue = 0.0
    expense_by_category = {}
    by_crop = {}

    for e in entries:
        crop_key = (e['crop'] or 'Uncategorized').capitalize()
        by_crop.setdefault(crop_key, {'expense': 0.0, 'revenue': 0.0})

        if e['entry_type'] == 'expense':
            total_expense += e['amount']
            expense_by_category[e['category']] = expense_by_category.get(e['category'], 0.0) + e['amount']
            by_crop[crop_key]['expense'] += e['amount']
        elif e['entry_type'] == 'revenue':
            total_revenue += e['amount']
            by_crop[crop_key]['revenue'] += e['amount']

    profit_by_crop = []
    for crop_name, vals in by_crop.items():
        profit_by_crop.append({
            'crop': crop_name,
            'expense': round(vals['expense'], 2),
            'revenue': round(vals['revenue'], 2),
            'profit': round(vals['revenue'] - vals['expense'], 2)
        })
    profit_by_crop.sort(key=lambda x: x['profit'], reverse=True)

    return {
        'total_expense': round(total_expense, 2),
        'total_revenue': round(total_revenue, 2),
        'net_profit': round(total_revenue - total_expense, 2),
        'expense_by_category': {k: round(v, 2) for k, v in expense_by_category.items()},
        'profit_by_crop': profit_by_crop
    }


# ==========================================
# FARMER-TO-BUYER MARKETPLACE FUNCTIONS
# ==========================================

def add_listing(user_id, crop, quantity_quintals, price_per_quintal, location_text, contact_phone, note=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO marketplace_listings
           (user_id, crop, quantity_quintals, price_per_quintal, location_text, contact_phone, note)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (user_id, crop, quantity_quintals, price_per_quintal, location_text, contact_phone, note)
    )
    conn.commit()
    listing_id = cursor.lastrowid
    conn.close()
    return listing_id

def get_active_listings(crop=None):
    """Browse active listings, most recent first, joined with the seller's username."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if crop:
        cursor.execute(
            '''SELECT l.*, u.username FROM marketplace_listings l
               JOIN users u ON l.user_id = u.id
               WHERE l.status = 'active' AND l.crop = ?
               ORDER BY l.created_at DESC''',
            (crop,)
        )
    else:
        cursor.execute(
            '''SELECT l.*, u.username FROM marketplace_listings l
               JOIN users u ON l.user_id = u.id
               WHERE l.status = 'active'
               ORDER BY l.created_at DESC'''
        )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_user_listings(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT * FROM marketplace_listings WHERE user_id = ? ORDER BY created_at DESC',
        (user_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def mark_listing_sold(listing_id, user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE marketplace_listings SET status = 'sold' WHERE id = ? AND user_id = ?",
        (listing_id, user_id)
    )
    conn.commit()
    conn.close()

def delete_listing(listing_id, user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM marketplace_listings WHERE id = ? AND user_id = ?', (listing_id, user_id))
    conn.commit()
    conn.close()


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
