import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

import torch
import torch.nn as nn
import torch.optim as optim

# Import from individual modules to keep sync
from ml_models.crop_recommendation import CROP_IDEAL_CONDITIONS
from ml_models.fertilizer_rec import FERTILIZER_INFO
from ml_models.price_prediction import CROP_BASE_PRICES
from ml_models.disease_prediction import DISEASE_CLASSES, PlantDiseaseEfficientNet

# Set random seed for reproducibility
np.random.seed(42)

# Create saved_models folder
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')
os.makedirs(MODELS_DIR, exist_ok=True)

print("Starting Smart Agriculture Model Training Script...")

# ==========================================
# 1. CROP RECOMMENDATION MODEL
# ==========================================
print("\n--- Training Crop Recommendation Model ---")
crop_data = []
for crop, conditions in CROP_IDEAL_CONDITIONS.items():
    # Generate 100 samples per crop
    for _ in range(100):
        row = {
            'N': np.random.uniform(conditions['N'][0], conditions['N'][1]),
            'P': np.random.uniform(conditions['P'][0], conditions['P'][1]),
            'K': np.random.uniform(conditions['K'][0], conditions['K'][1]),
            'temp': np.random.uniform(conditions['temp'][0], conditions['temp'][1]),
            'humidity': np.random.uniform(conditions['humidity'][0], conditions['humidity'][1]),
            'ph': np.random.uniform(conditions['ph'][0], conditions['ph'][1]),
            'rainfall': np.random.uniform(conditions['rainfall'][0], conditions['rainfall'][1]),
            'label': crop
        }
        # Add slight Gaussian noise to simulate real soil measurements
        row['N'] += np.random.normal(0, 3)
        row['P'] += np.random.normal(0, 3)
        row['K'] += np.random.normal(0, 2)
        row['temp'] += np.random.normal(0, 0.5)
        row['humidity'] += np.random.normal(0, 2)
        row['ph'] += np.random.normal(0, 0.1)
        row['rainfall'] += np.random.normal(0, 5)
        crop_data.append(row)

df_crop = pd.DataFrame(crop_data)
X_crop = df_crop.drop('label', axis=1)
y_crop = df_crop['label']

# Split and scale
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_crop, y_crop, test_size=0.2, random_state=42)
scaler_crop = StandardScaler()
X_train_c_scaled = scaler_crop.fit_transform(X_train_c)
X_test_c_scaled = scaler_crop.transform(X_test_c)

# Train RF
rf_crop = RandomForestClassifier(n_estimators=100, random_state=42)
rf_crop.fit(X_train_c_scaled, y_train_c)
print(f"Crop Recommendation Model Train Score: {rf_crop.score(X_train_c_scaled, y_train_c):.4f}")
print(f"Crop Recommendation Model Test Score: {rf_crop.score(X_test_c_scaled, y_test_c):.4f}")

# Save
joblib.dump(rf_crop, os.path.join(MODELS_DIR, 'crop_recommendation_model.joblib'))
joblib.dump(scaler_crop, os.path.join(MODELS_DIR, 'crop_scaler.joblib'))
print("Saved Crop Recommendation model and scaler.")


# ==========================================
# 2. FERTILIZER RECOMMENDATION MODEL
# ==========================================
print("\n--- Training Fertilizer Recommendation Model ---")
soils = ['sandy', 'loamy', 'clay', 'red', 'black']
crops = list(CROP_IDEAL_CONDITIONS.keys())

fert_data = []
for _ in range(1500):
    crop = np.random.choice(crops)
    soil = np.random.choice(soils)
    ideals = CROP_IDEAL_CONDITIONS[crop]
    
    # Generate random NPK soil measurements
    N = float(np.random.uniform(5, 140))
    P = float(np.random.uniform(5, 150))
    K = float(np.random.uniform(5, 210))
    
    # Determine the deficit and select label
    n_def = ideals['N'][0] - N
    p_def = ideals['P'][0] - P
    k_def = ideals['K'][0] - K
    
    # Simple rule-based label assignment for training
    if n_def > 25 and p_def <= 10 and k_def <= 10:
        label = 'Urea'
    elif p_def > 30 and n_def <= 15 and k_def <= 10:
        label = 'DAP'
    elif k_def > 25 and n_def <= 15 and p_def <= 15:
        label = 'MOP'
    elif n_def > 15 and p_def > 15 and k_def <= 10:
        # High N, High P, Low K needs
        label = '28-28-0' if n_def > 25 else '20-20-0'
    elif p_def > 30 and n_def > 10 and k_def > 10:
        label = '14-35-14'
    else:
        label = '10-26-26'
        
    fert_data.append({
        'soil': soil,
        'crop': crop,
        'N': N,
        'P': P,
        'K': K,
        'label': label
    })

df_fert = pd.DataFrame(fert_data)

# Encode categorical variables
le_soil = LabelEncoder()
df_fert['soil'] = le_soil.fit_transform(df_fert['soil'])

le_crop = LabelEncoder()
df_fert['crop'] = le_crop.fit_transform(df_fert['crop'])

X_fert = df_fert.drop('label', axis=1)
y_fert = df_fert['label']

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_fert, y_fert, test_size=0.2, random_state=42)

# Train RF Classifier
rf_fert = RandomForestClassifier(n_estimators=100, random_state=42)
rf_fert.fit(X_train_f, y_train_f)
print(f"Fertilizer Model Test Score: {rf_fert.score(X_test_f, y_test_f):.4f}")

# Save
joblib.dump(rf_fert, os.path.join(MODELS_DIR, 'fertilizer_model.joblib'))
joblib.dump({'soil': le_soil, 'crop': le_crop}, os.path.join(MODELS_DIR, 'fertilizer_encoders.joblib'))
print("Saved Fertilizer model and encoders.")


# ==========================================
# 3. YIELD PREDICTION MODEL (XGBoost)
# ==========================================
print("\n--- Training Yield Prediction Model ---")
yield_data = []

# Baseline yield scales (tons per hectare)
yield_baselines = {
    'rice': 4.5, 'maize': 5.8, 'chickpea': 1.6, 'kidneybeans': 1.8, 'pigeonpeas': 1.2,
    'mothbeans': 0.8, 'mungbean': 0.9, 'blackgram': 1.0, 'lentil': 1.1, 'pomegranate': 12.0,
    'banana': 38.0, 'mango': 8.5, 'grapes': 15.0, 'watermelon': 28.0, 'muskmelon': 22.0,
    'apple': 20.0, 'orange': 16.0, 'papaya': 42.0, 'coconut': 10.0, 'cotton': 2.8,
    'jute': 3.2, 'coffee': 1.4
}

for _ in range(2000):
    crop = np.random.choice(crops)
    ideals = CROP_IDEAL_CONDITIONS[crop]
    base_yield = yield_baselines.get(crop, 5.0)
    
    # Inputs: Area, Rainfall, Temperature, Humidity, Fertilizer Usage
    area = np.random.uniform(0.5, 50.0) # hectares
    rainfall = np.random.uniform(20, 300) # mm
    temp = np.random.uniform(10, 45) # °C
    humidity = np.random.uniform(15, 100) # %
    fertilizer = np.random.uniform(20, 250) # kg/ha
    
    # Yield function with environmental sensitivity
    # Compute deviations from optimal conditions
    temp_opt = sum(ideals['temp']) / 2.0
    temp_dev = abs(temp - temp_opt)
    
    rain_opt = sum(ideals['rainfall']) / 2.0
    rain_ratio = rainfall / rain_opt
    
    hum_opt = sum(ideals['humidity']) / 2.0
    hum_ratio = humidity / hum_opt
    
    # Base response curves
    temp_factor = np.exp(-0.02 * (temp_dev ** 2)) # Gaussian curve around optimum
    rain_factor = np.exp(-0.5 * ((rain_ratio - 1.0) ** 2))
    hum_factor = np.exp(-0.5 * ((hum_ratio - 1.0) ** 2))
    fert_factor = 0.5 + 0.5 * (1.0 - np.exp(-0.01 * fertilizer)) # diminishing returns for fertilizer
    
    # Calculate yield per hectare
    yield_per_ha = base_yield * temp_factor * rain_factor * hum_factor * fert_factor
    yield_per_ha += np.random.normal(0, base_yield * 0.05) # Add 5% noise
    yield_per_ha = max(0.1, yield_per_ha)
    
    yield_data.append({
        'crop': crop,
        'area': area,
        'rainfall': rainfall,
        'temp': temp,
        'humidity': humidity,
        'fertilizer': fertilizer,
        'yield_per_ha': yield_per_ha
    })

df_yield = pd.DataFrame(yield_data)

le_yield_crop = LabelEncoder()
df_yield['crop'] = le_yield_crop.fit_transform(df_yield['crop'])

X_yield = df_yield.drop('yield_per_ha', axis=1)
y_yield = df_yield['yield_per_ha']

X_train_y, X_test_y, y_train_y, y_test_y = train_test_split(X_yield, y_yield, test_size=0.2, random_state=42)

# Train XGBoost Regressor
xgb_yield = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
xgb_yield.fit(X_train_y, y_train_y)
print(f"Yield XGBoost Train R2 Score: {xgb_yield.score(X_train_y, y_train_y):.4f}")
print(f"Yield XGBoost Test R2 Score: {xgb_yield.score(X_test_y, y_test_y):.4f}")

# Save
joblib.dump(xgb_yield, os.path.join(MODELS_DIR, 'yield_model.joblib'))
joblib.dump({'crop': le_yield_crop}, os.path.join(MODELS_DIR, 'yield_encoders.joblib'))
print("Saved Yield model and encoders.")


# ==========================================
# 4. PRICE PREDICTION MODEL (XGBoost)
# ==========================================
print("\n--- Training Crop Price Prediction Model ---")
price_data = []

for _ in range(3000):
    crop = np.random.choice(crops)
    base_price = CROP_BASE_PRICES.get(crop, 3000)
    
    # Inputs: Crop, Month, Year
    month = np.random.randint(1, 13)
    year = np.random.randint(2020, 2028)
    
    # Simulate seasonal pricing (high in off-seasons)
    # Plus inflation (2% per year)
    inflation = 1.0 + 0.04 * (year - 2020)
    seasonality = 1.0 + np.sin(month * (2 * np.pi / 12)) * 0.12 # +/- 12% seasonality
    
    price = base_price * inflation * seasonality
    price += np.random.normal(0, base_price * 0.05) # Add 5% noise
    
    price_data.append({
        'crop': crop,
        'month': month,
        'year': year,
        'price': price
    })

df_price = pd.DataFrame(price_data)

le_price_crop = LabelEncoder()
df_price['crop'] = le_price_crop.fit_transform(df_price['crop'])

X_price = df_price.drop('price', axis=1)
y_price = df_price['price']

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_price, y_price, test_size=0.2, random_state=42)

# Train XGBoost
xgb_price = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
xgb_price.fit(X_train_p, y_train_p)
print(f"Price XGBoost Test R2 Score: {xgb_price.score(X_test_p, y_test_p):.4f}")

# Save
joblib.dump(xgb_price, os.path.join(MODELS_DIR, 'price_model.joblib'))
joblib.dump({'crop': le_price_crop}, os.path.join(MODELS_DIR, 'price_encoders.joblib'))
print("Saved Price model and encoders.")


# ==========================================
# 5. DISEASE PREDICTION MODEL (PyTorch EfficientNetB0)
# ==========================================
print("\n--- Training Plant Disease CNN Model (EfficientNetB0) ---")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Define model
disease_model = PlantDiseaseEfficientNet(num_classes=12).to(device)

# Generate synthetic image-like tensors (representing batches of 12 classes)
# Create a dummy training dataset of size 48 (4 samples per class)
num_classes = 12
samples_per_class = 4
total_samples = num_classes * samples_per_class

# Create random tensors mimicking 224x224 RGB images
synthetic_images = torch.randn(total_samples, 3, 224, 224)
synthetic_labels = torch.zeros(total_samples, dtype=torch.long)

for c in range(num_classes):
    for s in range(samples_per_class):
        idx = c * samples_per_class + s
        synthetic_labels[idx] = c
        # Inject unique features to different classes to speed up compilation/overfitting
        synthetic_images[idx, 0, :, :] += float(c) * 0.1  # slightly redder
        synthetic_images[idx, 1, :, :] += float(11 - c) * 0.1  # green variations

# Train briefly for 5 epochs to establish structure and weights
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(disease_model.parameters(), lr=0.005)

print("Starting training on synthetic dataset in memory...")
disease_model.train()
for epoch in range(5):
    optimizer.zero_grad()
    outputs = disease_model(synthetic_images.to(device))
    loss = criterion(outputs, synthetic_labels.to(device))
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/5 - Loss: {loss.item():.4f}")

# Save weights
torch.save(disease_model.state_dict(), os.path.join(MODELS_DIR, 'disease_model.pth'))
print("Saved Plant Disease EfficientNetB0 weights.")

print("\n==========================================")
print("ALL MODELS SUCCESSFULLY TRAINED AND SAVED!")
print("==========================================")
