"""
generate_datasets.py
──────────────────────────────────────────────────────────────────────────────
Generates ALL datasets used by the KhetBuddy Smart Irrigation API and saves
them as CSV files inside the  datasets/  folder.

Datasets produced:
  1. training_data.csv           – 10,000-row synthetic dataset used to train
                                   the RandomForest irrigation model
  2. crop_etc_reference.csv      – FAO-56 ETc (mm/day) per crop per stage
  3. crop_soil_config.csv        – Root depth & critical moisture per crop
  4. district_coordinates.csv    – 22 Punjab districts with lat / lon

Run:
    python generate_datasets.py
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "datasets")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. TRAINING DATA  (synthetic — mirrors train_model_script.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

CROP_ETC = {
    "Rice":      {"Seedling": 5.0, "Vegetative": 7.0, "Flowering": 8.0, "Ripening": 4.0},
    "Wheat":     {"Seedling": 3.0, "Vegetative": 5.0, "Flowering": 6.0, "Ripening": 3.5},
    "Maize":     {"Seedling": 3.5, "Vegetative": 6.0, "Flowering": 7.5, "Ripening": 4.0},
    "Sugarcane": {"Seedling": 4.0, "Vegetative": 8.0, "Flowering": 9.0, "Ripening": 5.0},
    "Cotton":    {"Seedling": 3.0, "Vegetative": 6.5, "Flowering": 7.0, "Ripening": 4.5},
}

records = []
for crop, stages in CROP_ETC.items():
    for stage, daily_etc in stages.items():
        weekly_etc = daily_etc * 7
        for _ in range(500):
            soil_moisture      = np.random.uniform(10, 90)
            weekly_rain        = np.random.uniform(0, 80)
            last_irrigation    = np.random.uniform(0, 60)

            soil_contribution  = (soil_moisture / 100) * 15
            rain_contribution  = min(weekly_rain, weekly_etc)
            prev_irr_benefit   = last_irrigation * 0.2

            irrigation_needed  = weekly_etc - rain_contribution - soil_contribution - prev_irr_benefit
            irrigation_needed  = max(0, irrigation_needed)

            noise = np.random.normal(0, weekly_etc * 0.1)
            irrigation_needed  = max(0, irrigation_needed + noise)

            records.append({
                "crop":                  crop,
                "stage":                 stage,
                "daily_etc_mm":          daily_etc,
                "weekly_etc_mm":         round(weekly_etc, 2),
                "soil_moisture_pct":     round(soil_moisture, 2),
                "weekly_rain_mm":        round(weekly_rain, 2),
                "last_irrigation_mm":    round(last_irrigation, 2),
                "irrigation_needed_mm":  round(irrigation_needed, 2),
            })

df_train = pd.DataFrame(records)
path1 = os.path.join(OUTPUT_DIR, "training_data.csv")
df_train.to_csv(path1, index=False)
print(f"✅  training_data.csv          — {len(df_train):,} rows  →  {path1}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CROP ETc REFERENCE TABLE
# ─────────────────────────────────────────────────────────────────────────────

etc_rows = []
for crop, stages in CROP_ETC.items():
    for stage, daily_etc in stages.items():
        etc_rows.append({
            "crop":            crop,
            "stage":           stage,
            "daily_etc_mm":    daily_etc,
            "weekly_etc_mm":   round(daily_etc * 7, 2),
            "source":          "FAO-56 (adjusted for Indian conditions)",
        })

df_etc = pd.DataFrame(etc_rows)
path2 = os.path.join(OUTPUT_DIR, "crop_etc_reference.csv")
df_etc.to_csv(path2, index=False)
print(f"✅  crop_etc_reference.csv     — {len(df_etc):,} rows  →  {path2}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. CROP SOIL CONFIG  (root depth + critical moisture thresholds)
# ─────────────────────────────────────────────────────────────────────────────

ROOT_DEPTH = {
    "Rice": 300, "Wheat": 600, "Maize": 700, "Sugarcane": 500, "Cotton": 800,
}
CRITICAL_MOISTURE = {
    "Rice": 40, "Wheat": 30, "Maize": 30, "Sugarcane": 35, "Cotton": 25,
}

soil_rows = []
for crop in ROOT_DEPTH:
    soil_rows.append({
        "crop":                         crop,
        "root_depth_mm":                ROOT_DEPTH[crop],
        "critical_moisture_threshold_pct": CRITICAL_MOISTURE[crop],
        "daily_evaporation_mm":         3.0,
        "note": (
            "Emergency irrigation triggered when soil moisture < threshold. "
            "Evaporation = 3 mm/day (≈21 mm/week) applied in carryover model."
        ),
    })

df_soil = pd.DataFrame(soil_rows)
path3 = os.path.join(OUTPUT_DIR, "crop_soil_config.csv")
df_soil.to_csv(path3, index=False)
print(f"✅  crop_soil_config.csv       — {len(df_soil):,} rows  →  {path3}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. PUNJAB DISTRICT COORDINATES
# ─────────────────────────────────────────────────────────────────────────────

PUNJAB_DISTRICTS = {
    "Amritsar":          (31.634, 74.872),
    "Ludhiana":          (30.901, 75.857),
    "Jalandhar":         (31.327, 75.576),
    "Patiala":           (30.339, 76.386),
    "Bathinda":          (30.210, 74.945),
    "Mohali":            (30.705, 76.729),
    "Gurdaspur":         (32.039, 75.406),
    "Hoshiarpur":        (31.534, 75.912),
    "Firozpur":          (30.924, 74.613),
    "Faridkot":          (30.673, 74.756),
    "Moga":              (30.817, 75.171),
    "Sangrur":           (30.245, 75.844),
    "Barnala":           (30.378, 75.546),
    "Mansa":             (29.988, 75.395),
    "Fatehgarh Sahib":   (30.648, 76.389),
    "Rupnagar":          (30.969, 76.524),
    "Nawanshahr":        (31.124, 76.116),
    "Tarn Taran":        (31.451, 74.928),
    "Kapurthala":        (31.381, 75.381),
    "Pathankot":         (32.274, 75.652),
    "Fazilka":           (30.400, 74.030),
    "Muktsar":           (30.473, 74.516),
}

dist_rows = [
    {"district": name, "latitude": lat, "longitude": lon, "weather_source": "Open-Meteo API"}
    for name, (lat, lon) in PUNJAB_DISTRICTS.items()
]
df_dist = pd.DataFrame(dist_rows)
path4 = os.path.join(OUTPUT_DIR, "district_coordinates.csv")
df_dist.to_csv(path4, index=False)
print(f"✅  district_coordinates.csv   — {len(df_dist):,} rows  →  {path4}")


# ─────────────────────────────────────────────────────────────────────────────
print(f"\n🎉  All {4} datasets saved to:  {OUTPUT_DIR}/")
