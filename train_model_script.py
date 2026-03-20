import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

np.random.seed(42)
print('✅ All imports successful.')

# ETc values (mm/day) from config.py
CROP_ETC = {
    'Rice':      {'Seedling': 5.0, 'Vegetative': 7.0, 'Flowering': 8.0, 'Ripening': 4.0},
    'Wheat':     {'Seedling': 3.0, 'Vegetative': 5.0, 'Flowering': 6.0, 'Ripening': 3.5},
    'Maize':     {'Seedling': 3.5, 'Vegetative': 6.0, 'Flowering': 7.5, 'Ripening': 4.0},
    'Sugarcane': {'Seedling': 4.0, 'Vegetative': 8.0, 'Flowering': 9.0, 'Ripening': 5.0},
    'Cotton':    {'Seedling': 3.0, 'Vegetative': 6.5, 'Flowering': 7.0, 'Ripening': 4.5},
}

records = []

for crop, stages in CROP_ETC.items():
    for stage, daily_etc in stages.items():
        weekly_etc = daily_etc * 7
        for _ in range(500):
            soil_moisture       = np.random.uniform(10, 90)
            weekly_rain         = np.random.uniform(0, 80)
            last_irrigation     = np.random.uniform(0, 60)

            soil_contribution   = (soil_moisture / 100) * 15
            rain_contribution   = min(weekly_rain, weekly_etc)
            prev_irr_benefit    = last_irrigation * 0.2

            irrigation_needed   = weekly_etc - rain_contribution - soil_contribution - prev_irr_benefit
            irrigation_needed   = max(0, irrigation_needed)

            noise = np.random.normal(0, weekly_etc * 0.1)
            irrigation_needed = max(0, irrigation_needed + noise)

            records.append({
                'crop':              crop,
                'stage':             stage,
                'soil_moisture':     round(soil_moisture, 2),
                'weekly_rain_mm':    round(weekly_rain, 2),
                'last_irrigation_mm': round(last_irrigation, 2),
                'irrigation_needed_mm': round(irrigation_needed, 2),
            })

df = pd.DataFrame(records)
print(f'Dataset shape: {df.shape}')

df_model = df.copy()
crop_encoder  = LabelEncoder()
stage_encoder = LabelEncoder()

df_model['crop']  = crop_encoder.fit_transform(df_model['crop'])
df_model['stage'] = stage_encoder.fit_transform(df_model['stage'])

FEATURE_COLS = ['crop', 'stage', 'soil_moisture', 'weekly_rain_mm', 'last_irrigation_mm']
TARGET_COL   = 'irrigation_needed_mm'

X = df_model[FEATURE_COLS]
y = df_model[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f'MAE: {mean_absolute_error(y_test, y_pred):.3f} mm')
print(f'R² Score: {r2_score(y_test, y_pred):.4f}')

os.makedirs('ml_model', exist_ok=True)
joblib.dump(model, 'ml_model/irrigation_model.pkl')
joblib.dump({'crop': crop_encoder, 'stage': stage_encoder}, 'ml_model/encoders.pkl')
print('✅ Model + encoders saved to ml_model/')
