import os
import sys

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

DEFAULT_SECRET_KEY = 'agri-prediction-secret-key-314159'


class Config:
    # Flask Session Secret Key -- MUST be overridden in production. See the
    # warning in init_app() below; a shared, known key lets anyone forge a
    # login session for any user.
    SECRET_KEY = os.environ.get('SECRET_KEY', DEFAULT_SECRET_KEY)

    # Debug mode is OFF unless explicitly turned on. Flask's debug mode ships
    # an interactive debugger that lets a visitor who triggers a 500 error
    # execute arbitrary Python on the server -- never enable it on a public
    # deployment. Set FLASK_DEBUG=1 only for local development.
    DEBUG = os.environ.get('FLASK_DEBUG', '0') == '1'

    # True once this looks like a real deployment (a SECRET_KEY was actually
    # set) rather than a fresh local checkout. Used only to decide whether to
    # print startup warnings -- it does not gate any security behavior itself.
    IS_PRODUCTION = os.environ.get('SECRET_KEY') is not None

    # Upload folder for leaf images
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # Max 16MB file uploads

    # Session cookie hardening. SECURE requires the site to actually be served
    # over HTTPS -- it defaults off so local http://localhost dev still works,
    # but any real deployment should set SESSION_COOKIE_SECURE=1 once HTTPS is
    # in place (a reverse proxy terminating TLS in front of gunicorn/waitress).
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    SESSION_COOKIE_SECURE = os.environ.get('SESSION_COOKIE_SECURE', '0') == '1'

    # API Configurations (can be read from environment variables or custom config file)
    OPENWEATHER_API_KEY = os.environ.get('OPENWEATHER_API_KEY', '')
    GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')
    # Free key from https://data.gov.in (register -> My Account -> API Keys) for real
    # daily mandi commodity prices. Without it, Price Predictor falls back to the
    # trained forecast model only.
    DATA_GOV_API_KEY = os.environ.get('DATA_GOV_API_KEY', '')

    # Twilio (https://www.twilio.com) for pushing dashboard alerts to a farmer's
    # phone via SMS/WhatsApp instead of requiring them to check the web app.
    TWILIO_ACCOUNT_SID = os.environ.get('TWILIO_ACCOUNT_SID', '')
    TWILIO_AUTH_TOKEN = os.environ.get('TWILIO_AUTH_TOKEN', '')
    TWILIO_SMS_FROM = os.environ.get('TWILIO_SMS_FROM', '')          # e.g. +15017122661
    TWILIO_WHATSAPP_FROM = os.environ.get('TWILIO_WHATSAPP_FROM', '')  # e.g. +14155238886 (Twilio sandbox)

    @staticmethod
    def init_app(app):
        # Ensure upload folder exists
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)

        # Loud, impossible-to-miss startup warnings for the mistakes that are
        # easy to make once and forget about until they bite in production.
        if Config.SECRET_KEY == DEFAULT_SECRET_KEY:
            print(
                "\n*** WARNING: SECRET_KEY is still the default value. "
                "Anyone who reads the source can forge login sessions. "
                "Set the SECRET_KEY environment variable before deploying. ***\n",
                file=sys.stderr
            )
        if Config.DEBUG:
            print(
                "\n*** WARNING: Flask debug mode is ON. Never run with debug mode "
                "enabled on a server reachable from the internet -- it lets a "
                "visitor execute code on the server. Unset FLASK_DEBUG for "
                "production. ***\n",
                file=sys.stderr
            )
