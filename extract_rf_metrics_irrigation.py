"""
KhetBuddy Irrigation API — RF Metrics Extractor
================================================
Evaluates the trained RF model and saves ml_model/rf_metrics.json.
Run:  python extract_rf_metrics_irrigation.py
"""

import json, sys, warnings, numpy as np, joblib
warnings.filterwarnings("ignore")
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score

MODEL_DIR     = Path("ml_model")
MODEL_PATH    = MODEL_DIR / "irrigation_model.pkl"
ENCODERS_PATH = MODEL_DIR / "encoders.pkl"
RF_METRICS    = MODEL_DIR / "rf_metrics.json"
RF_METRICS_V2 = MODEL_DIR / "rf_metrics.json"   # same path — written fresh

CROP_ETC = {
    "Rice":      {"Seedling": 5.0, "Vegetative": 7.0, "Flowering": 8.0, "Ripening": 4.0},
    "Wheat":     {"Seedling": 3.0, "Vegetative": 5.0, "Flowering": 6.0, "Ripening": 3.5},
    "Maize":     {"Seedling": 3.5, "Vegetative": 6.0, "Flowering": 7.5, "Ripening": 4.0},
    "Sugarcane": {"Seedling": 4.0, "Vegetative": 8.0, "Flowering": 9.0, "Ripening": 5.0},
    "Cotton":    {"Seedling": 3.0, "Vegetative": 6.5, "Flowering": 7.0, "Ripening": 4.5},
}
RANDOM_SEED = 42

def generate_dataset():
    np.random.seed(RANDOM_SEED)
    records = []
    for crop, stages in CROP_ETC.items():
        for stage, daily_etc in stages.items():
            weekly_etc = daily_etc * 7
            for _ in range(500):
                sm  = np.random.uniform(10, 90)
                wr  = np.random.uniform(0, 80)
                li  = np.random.uniform(0, 60)
                irr = max(0, weekly_etc - min(wr, weekly_etc) - (sm/100)*15 - li*0.2
                          + np.random.normal(0, weekly_etc * 0.1))
                records.append({"crop": crop, "stage": stage,
                                "soil_moisture": round(sm, 2),
                                "weekly_rain_mm": round(wr, 2),
                                "last_irrigation_mm": round(li, 2),
                                "irrigation_needed_mm": round(irr, 2)})
    import pandas as pd
    return pd.DataFrame(records)

def main():
    print("\n[RF-Metrics] Retraining RF from scratch (avoids sklearn version issues)...")
    df = generate_dataset()
    import pandas as pd

    # Encode crop + stage
    crop_enc  = LabelEncoder().fit(df["crop"])
    stage_enc = LabelEncoder().fit(df["stage"])
    df_model  = df.copy()
    df_model["crop"]  = crop_enc.transform(df["crop"])
    df_model["stage"] = stage_enc.transform(df["stage"])

    FEATS  = ["crop","stage","soil_moisture","weekly_rain_mm","last_irrigation_mm"]
    TARGET = "irrigation_needed_mm"
    X = df_model[FEATS].values.astype(float)
    y = df_model[TARGET].values.astype(float)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)

    # Train with same hyperparams as the original notebook
    model = RandomForestRegressor(n_estimators=100, max_depth=10,
                                  random_state=RANDOM_SEED, n_jobs=-1)
    model.fit(X_tr, y_tr)

    # Save refreshed model + encoders (replaces old sklearn-1.8 pickle)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump({"crop": crop_enc, "stage": stage_enc}, ENCODERS_PATH)
    print("[RF-Metrics] Model retrained and saved (current sklearn version).")

    def m(yt, yp):
        return {"rmse": round(float(np.sqrt(mean_squared_error(yt,yp))),4),
                "r2":   round(float(r2_score(yt,yp)),4),
                "mae":  round(float(np.mean(np.abs(yt-yp))),4),
                "mape": round(float(np.mean(np.abs((yt-yp)/np.maximum(yt,1)))*100),4)}

    y_pred_tr = model.predict(X_tr)
    y_pred_te = model.predict(X_te)
    tr_m = m(y_tr, y_pred_tr)
    te_m = m(y_te, y_pred_te)
    fi   = dict(zip(FEATS, model.feature_importances_.tolist()))

    out = {"model": "RandomForest", "n_estimators": model.n_estimators,
           "max_depth": model.max_depth,
           "train": tr_m, "test": te_m,
           "test_y_pred":  y_pred_te.tolist(),
           "test_y_true":  y_te.tolist(),
           "train_y_pred": y_pred_tr.tolist(),
           "train_y_true": y_tr.tolist(),
           "feature_importances": fi}

    RF_METRICS.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n{'='*55}")
    print(f"  RF TEST  | RMSE={te_m['rmse']:.4f}  R2={te_m['r2']:.4f}  MAPE={te_m['mape']:.2f}%")
    print(f"  RF TRAIN | RMSE={tr_m['rmse']:.4f}  R2={tr_m['r2']:.4f}  MAPE={tr_m['mape']:.2f}%")
    print(f"{'='*55}")
    print(f"[OK]  Saved -> {RF_METRICS}")
    print("   Next: python train_dl_irrigation.py")

if __name__ == "__main__":
    main()
