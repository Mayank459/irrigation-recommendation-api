# utils/ml_predictor.py
# ─────────────────────────────────────────────────────────────────────────────
# Loads either the Random Forest (default) or the PyTorch MLP model and
# exposes a unified predict_irrigation() function used by irrigation_engine.py.
#
# Backend selection:
#   env var  IRRIGATION_MODEL_BACKEND = "rf"  → Random Forest  (default)
#                                      = "dl"  → PyTorch MLP
#
# Both model files are kept on disk — switching backends does not delete either.
#
# If the selected model file is missing, the predictor falls back to the RF;
# if RF is also missing it returns 0.0 (caller uses ETc-based estimate).
# ─────────────────────────────────────────────────────────────────────────────

import os
import joblib
import numpy as np

# ── Path constants ────────────────────────────────────────────────────────────
MODEL_DIR      = os.path.join(os.path.dirname(__file__), "..", "ml_model")
RF_MODEL_PATH  = os.path.join(MODEL_DIR, "irrigation_model.pkl")
RF_ENC_PATH    = os.path.join(MODEL_DIR, "encoders.pkl")
DL_MODEL_PATH  = os.path.join(MODEL_DIR, "dl_irrigation_model.pt")
DL_SCALER_PATH = os.path.join(MODEL_DIR, "dl_scaler.pkl")

# ── Which backend to use ──────────────────────────────────────────────────────
# Set  IRRIGATION_MODEL_BACKEND=dl  in your environment / .env to use the MLP.
# Defaults to "rf" so the existing API behaviour is unchanged unless opted-in.
_BACKEND = os.getenv("IRRIGATION_MODEL_BACKEND", "rf").strip().lower()

# ── Module-level lazy cache ───────────────────────────────────────────────────
_rf_model    = None
_rf_encoders = None

_dl_model    = None   # IrrigationMLP instance
_dl_scaler   = None   # fitted StandardScaler
_dl_config   = None   # dict with input_dim, hidden_sizes, dropout_rates


# ── DL model class (kept here to avoid circular imports) ─────────────────────
def _build_dl_model(config):
    """Build IrrigationMLP from saved config dict (no torch import at module level)."""
    import torch
    import torch.nn as nn

    class _MLP(nn.Module):
        def __init__(self, input_dim, hidden_sizes, dropout_rates):
            super().__init__()
            layers = []
            in_d = input_dim
            for h, d in zip(hidden_sizes, dropout_rates):
                layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(d)]
                in_d = h
            layers.append(nn.Linear(in_d, 1))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x).squeeze(-1)

    m = _MLP(config["input_dim"], config["hidden_sizes"], config["dropout_rates"])
    return m


# ── Loaders ───────────────────────────────────────────────────────────────────
def _load_rf():
    global _rf_model, _rf_encoders
    if _rf_model is None and os.path.exists(RF_MODEL_PATH):
        _rf_model    = joblib.load(RF_MODEL_PATH)
        _rf_encoders = joblib.load(RF_ENC_PATH)


def _load_dl():
    global _dl_model, _dl_scaler, _dl_config
    if _dl_model is not None:
        return  # already loaded
    if not os.path.exists(DL_MODEL_PATH) or not os.path.exists(DL_SCALER_PATH):
        return  # not trained yet

    import torch
    ckpt      = torch.load(DL_MODEL_PATH, map_location="cpu", weights_only=False)
    _dl_config = ckpt["config"]
    _dl_model  = _build_dl_model(_dl_config)
    _dl_model.load_state_dict(ckpt["model_state_dict"])
    _dl_model.eval()
    _dl_scaler = joblib.load(DL_SCALER_PATH)


# ── Public API ────────────────────────────────────────────────────────────────
def predict_irrigation(
    crop: str,
    stage: str,
    soil_moisture: float,
    weekly_rain_mm: float,
    last_week_irrigation_mm: float,
) -> float:
    """
    Predicts irrigation_needed_mm using the configured backend.

    Feature order must match training:
      [crop_enc, stage_enc, soil_moisture, weekly_rain_mm, last_irrigation_mm]

    Returns 0.0 on failure (caller falls back to ETc estimate).
    """
    backend = _BACKEND

    # ── DL backend ────────────────────────────────────────────────────────────
    if backend == "dl":
        _load_dl()
        if _dl_model is None:
            # DL not trained yet — fall through to RF
            backend = "rf"
        else:
            try:
                import torch
                from sklearn.preprocessing import LabelEncoder

                # Encode crop and stage the same way as training
                # (ordinal: Rice=3, Wheat=4, Maize=2, Sugarcane=?, Cotton=0 — use fitted scaler)
                # We hard-map to alphabetical label encoding (LabelEncoder default)
                _CROPS  = ["Cotton", "Maize", "Rice", "Sugarcane", "Wheat"]
                _STAGES = ["Flowering", "Ripening", "Seedling", "Vegetative"]
                crop_enc  = _CROPS.index(crop) if crop in _CROPS else 0
                stage_enc = _STAGES.index(stage) if stage in _STAGES else 0

                raw = np.array([[crop_enc, stage_enc,
                                  soil_moisture, weekly_rain_mm,
                                  last_week_irrigation_mm]], dtype=np.float32)
                scaled = _dl_scaler.transform(raw).astype(np.float32)
                xt     = torch.tensor(scaled)
                with torch.no_grad():
                    pred = _dl_model(xt).item()
                return round(max(0.0, float(pred)), 2)
            except Exception:
                backend = "rf"   # degrade gracefully

    # ── RF backend (default) ──────────────────────────────────────────────────
    if backend == "rf":
        _load_rf()
        if _rf_model is None:
            return 0.0
        try:
            crop_enc  = _rf_encoders["crop"].transform([crop])[0]
            stage_enc = _rf_encoders["stage"].transform([stage])[0]
            features  = np.array([[crop_enc, stage_enc,
                                    soil_moisture, weekly_rain_mm,
                                    last_week_irrigation_mm]])
            pred = _rf_model.predict(features)[0]
            return round(float(pred), 2)
        except Exception:
            return 0.0

    return 0.0


def is_model_loaded() -> bool:
    """Returns True if the active backend model is available."""
    if _BACKEND == "dl":
        _load_dl()
        return _dl_model is not None
    _load_rf()
    return _rf_model is not None


def active_backend() -> str:
    """Returns the name of the currently active model backend."""
    return "DL_MLP" if _BACKEND == "dl" else "RandomForest"
