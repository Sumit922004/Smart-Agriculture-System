import os

class Config:
    # Flask Session Secret Key
    SECRET_KEY = os.environ.get('SECRET_KEY', 'agri-prediction-secret-key-314159')
    
    # Upload folder for leaf images
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # Max 16MB file uploads
    
    # API Configurations (can be read from environment variables or custom config file)
    OPENWEATHER_API_KEY = os.environ.get('OPENWEATHER_API_KEY', '')
    GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')
    
    @staticmethod
    def init_app(app):
        # Ensure upload folder exists
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
