"""
Retrains the Crop Recommendation and Fertilizer Recommendation models on real
public datasets, replacing the versions in train_models.py that were trained
on purely synthetic/formula-generated data (see ml_models/datasets/*.csv for
the raw data and their sources below).

Run from the project root:
    python -m ml_models.train_real_data

Sources:
- crop_recommendation.csv: the standard "Crop Recommendation Dataset"
  (2200 real soil/climate/crop records, 22 crops), widely mirrored on GitHub
  and Kaggle (kaggle.com/datasets/atharvaingle/crop-recommendation-dataset).
  This soil-only model is the fallback used when no farm location is chosen;
  with a location, crops are ranked by train_crop_suitability.py instead,
  which covers 40 crops from real district records.
- fertilizer_prediction.csv: the standard "Fertilizer Prediction" dataset
  (99 records), kaggle.com/datasets/gdabhishek/fertilizer-prediction.
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

np.random.seed(42)

DATASETS_DIR = os.path.join(os.path.dirname(__file__), 'datasets')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print("Retraining on REAL data (not synthetic)")
print("=" * 60)

# ==========================================
# 1. CROP RECOMMENDATION (soil-only fallback) -- real 2200-row dataset
# ==========================================
print("\n--- Crop Recommendation, soil-only (real data: crop_recommendation.csv) ---")
df_crop = pd.read_csv(os.path.join(DATASETS_DIR, 'crop_recommendation.csv'))
df_crop.columns = [c.strip().lower() for c in df_crop.columns]
print(f"Rows: {len(df_crop)}, Classes: {df_crop['label'].nunique()}")

X_crop = df_crop[['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall']]
y_crop = df_crop['label'].str.lower()

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_crop, y_crop, test_size=0.2, random_state=42, stratify=y_crop
)
scaler_crop = StandardScaler()
X_train_c_scaled = scaler_crop.fit_transform(X_train_c)
X_test_c_scaled = scaler_crop.transform(X_test_c)

rf_crop = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
rf_crop.fit(X_train_c_scaled, y_train_c)

train_acc = rf_crop.score(X_train_c_scaled, y_train_c)
test_acc = rf_crop.score(X_test_c_scaled, y_test_c)
print(f"Overall train accuracy: {train_acc:.4f}")
print(f"Overall test accuracy:  {test_acc:.4f}  (held-out 20%, {len(y_test_c)} samples)")

cv_scores = cross_val_score(rf_crop, scaler_crop.transform(X_crop), y_crop, cv=5)
print(f"5-fold CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

feature_names = X_crop.columns.tolist()
importances = sorted(zip(feature_names, rf_crop.feature_importances_), key=lambda x: -x[1])
print("Feature importance:", ', '.join(f"{n}={v:.3f}" for n, v in importances))

joblib.dump(rf_crop, os.path.join(MODELS_DIR, 'crop_recommendation_model.joblib'))
joblib.dump(scaler_crop, os.path.join(MODELS_DIR, 'crop_scaler.joblib'))
print("Saved crop_recommendation_model.joblib and crop_scaler.joblib")


# ==========================================
# 2. FERTILIZER RECOMMENDATION -- real 99-row dataset
# ==========================================
print("\n--- Fertilizer Recommendation (real data: fertilizer_prediction.csv) ---")
df_fert = pd.read_csv(os.path.join(DATASETS_DIR, 'fertilizer_prediction.csv'))
df_fert.columns = [c.strip() for c in df_fert.columns]
print(f"Rows: {len(df_fert)}, Classes: {df_fert['Fertilizer Name'].nunique()}")
print("Class distribution:", dict(df_fert['Fertilizer Name'].value_counts()))

# Normalize label spelling to match the app's existing FERTILIZER_INFO keys
# (e.g. "20-20" -> "20-20-0"); "17-17-17" and "10-26-26" already match.
label_map = {'20-20': '20-20-0', '28-28': '28-28-0'}
df_fert['Fertilizer Name'] = df_fert['Fertilizer Name'].replace(label_map)

le_soil = LabelEncoder()
df_fert['Soil Type'] = df_fert['Soil Type'].str.lower()
df_fert['soil_enc'] = le_soil.fit_transform(df_fert['Soil Type'])

le_crop = LabelEncoder()
df_fert['Crop Type'] = df_fert['Crop Type'].str.lower()
df_fert['crop_enc'] = le_crop.fit_transform(df_fert['Crop Type'])

X_fert = df_fert[['soil_enc', 'crop_enc', 'Nitrogen', 'Phosphorous', 'Potassium']]
X_fert.columns = ['soil', 'crop', 'N', 'P', 'K']
y_fert = df_fert['Fertilizer Name']

# This dataset is small (99 rows, smallest class has 7) -- a single 80/20
# split would be too noisy to mean much, so cross-validation is the more
# honest way to report expected accuracy. The final model saved for the app
# is still fit on ALL rows, since there's no separate deployment benefit to
# holding data back once we've already measured generalization via CV.
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
rf_fert_cv = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
cv_scores_fert = cross_val_score(rf_fert_cv, X_fert, y_fert, cv=cv)
print(f"3-fold CV accuracy: {cv_scores_fert.mean():.4f} (+/- {cv_scores_fert.std():.4f})")
print("NOTE: this dataset is small (99 rows across 7 classes) -- treat this")
print("      accuracy as indicative, not a tight guarantee, and prefer more")
print("      data here over further hyperparameter tuning if it's available.")

rf_fert = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
rf_fert.fit(X_fert, y_fert)
print(f"Full-data train accuracy: {rf_fert.score(X_fert, y_fert):.4f}")

joblib.dump(rf_fert, os.path.join(MODELS_DIR, 'fertilizer_model.joblib'))
joblib.dump({'soil': le_soil, 'crop': le_crop}, os.path.join(MODELS_DIR, 'fertilizer_encoders.joblib'))
print("Saved fertilizer_model.joblib and fertilizer_encoders.joblib")


# ==========================================
# 3. YIELD PREDICTION -- real FAOSTAT data (17 of 27 crops)
# ==========================================
print("\n--- Yield Prediction (real data: yield_data.csv) ---")
df_yield = pd.read_csv(os.path.join(DATASETS_DIR, 'yield_data.csv'))
print(f"Rows: {len(df_yield)}, Crops with real data: {sorted(df_yield['crop'].unique())}")
print("NOTE: FAOSTAT's public India series doesn't cover every app crop (no")
print("      pulses besides lentil, no cotton/jute/pomegranate/tobacco). Those")
print("      crops use yield_prediction.py's rule-based fallback at inference")
print("      instead -- see REFERENCE_YIELD_T_HA there.")

le_yield_crop = LabelEncoder()
df_yield['crop_enc'] = le_yield_crop.fit_transform(df_yield['crop'])

X_yield = df_yield[['crop_enc', 'year', 'rainfall_mm', 'temperature_c']]
y_yield = df_yield['yield_t_ha']

X_train_y, X_test_y, y_train_y, y_test_y = train_test_split(X_yield, y_yield, test_size=0.2, random_state=42)

import xgboost as xgb
xgb_yield = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42)
xgb_yield.fit(X_train_y, y_train_y)
print(f"Train R2: {xgb_yield.score(X_train_y, y_train_y):.4f}")
print(f"Test R2:  {xgb_yield.score(X_test_y, y_test_y):.4f}  ({len(y_test_y)} held-out samples)")

# Yield varies by orders of magnitude across these 13 crops (banana ~35 t/ha
# vs. lentil ~1 t/ha) -- R2 alone can look artificially high just from crop
# separation, so also report mean absolute error in real units.
from sklearn.metrics import mean_absolute_error
preds = xgb_yield.predict(X_test_y)
mae = mean_absolute_error(y_test_y, preds)
print(f"Test MAE: {mae:.2f} t/ha")

joblib.dump(xgb_yield, os.path.join(MODELS_DIR, 'yield_model.joblib'))
joblib.dump({'crop': le_yield_crop}, os.path.join(MODELS_DIR, 'yield_encoders.joblib'))
print("Saved yield_model.joblib and yield_encoders.joblib")


print("\n" + "=" * 60)
print("Done. Restart the Flask app to pick up the retrained models.")
print("=" * 60)
