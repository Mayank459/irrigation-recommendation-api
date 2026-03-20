# utils/ml_predictor.py
# ─────────────────────────────────────────────────────────────────────────────
# Loads the trained RandomForest model (from train_model.ipynb) and exposes a
# simple predict_irrigation() function.
#
# The ML model gives a DATA-DRIVEN estimate of irrigation need.
# The rule-based engine (irrigation_engine.py) then applies constraints like
# rain clusters, emergency triggers, etc. on top of this estimate.
#
# If the model file doesn't exist yet (before running the notebook), the
# predictor falls back gracefully to the ETc-based estimate.
# ─────────────────────────────────────────────────────────────────────────────

import os
import joblib
import numpy as np

# Path to saved model artifacts
MODEL_DIR     = os.path.join(os.path.dirname(__file__), "..", "ml_model")
MODEL_PATH    = os.path.join(MODEL_DIR, "irrigation_model.pkl")
ENCODERS_PATH = os.path.join(MODEL_DIR, "encoders.pkl")

# Load model and encoders once at startup (module-level cache)
_model    = None
_encoders = None

def _load_model():
    """Load the model and encoders from disk (only once)."""
    global _model, _encoders
    if _model is None and os.path.exists(MODEL_PATH):
        _model    = joblib.load(MODEL_PATH)
        _encoders = joblib.load(ENCODERS_PATH)


def predict_irrigation(
    crop: str,
    stage: str,
    soil_moisture: float,
    weekly_rain_mm: float,
    last_week_irrigation_mm: float,
) -> float:
    """
    Predicts required irrigation (mm) using the trained ML model.

    Features used (must match what the notebook trained on):
        1. crop          (label-encoded)
        2. stage         (label-encoded)
        3. soil_moisture (%)
        4. weekly_rain   (mm)
        5. last_irrigation (mm)

    Returns:
        Predicted irrigation need in mm. Falls back to 0.0 if model not loaded.
    """
    _load_model()

    if _model is None:
        # Model not trained yet — return 0 (caller uses ETc fallback)
        return 0.0

    try:
        crop_encoded  = _encoders["crop"].transform([crop])[0]
        stage_encoded = _encoders["stage"].transform([stage])[0]

        features = np.array([[
            crop_encoded,
            stage_encoded,
            soil_moisture,
            weekly_rain_mm,
            last_week_irrigation_mm,
        ]])

        prediction = _model.predict(features)[0]
        return round(float(prediction), 2)

    except Exception:
        # If encoding fails (unseen crop/stage), fall back gracefully
        return 0.0


def is_model_loaded() -> bool:
    """Returns True if the ML model is available."""
    _load_model()
    return _model is not None
