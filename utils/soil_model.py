# utils/soil_model.py
# ─────────────────────────────────────────────────────────────────────────────
# Implements the Soil Moisture Carryover Model from the design doc:
#
#   Soil Moisture = Previous Moisture + Irrigation + Rain − Evaporation
#
# Why this matters:
#   Soil does NOT reset to zero every week. Whatever moisture was in the ground
#   last week carries forward. If we ignore this, we overwater.
# ─────────────────────────────────────────────────────────────────────────────

from config import DAILY_EVAPORATION_MM, CRITICAL_MOISTURE_PERCENT, ROOT_DEPTH


def calculate_soil_moisture_after_carryover(
    crop: str,
    current_moisture_percent: float,
    last_week_irrigation_mm: float,
    last_week_rain_mm: float
) -> float:
    """
    Estimates current effective soil moisture after accounting for
    last week's irrigation and rainfall minus 7 days of evaporation.

    Args:
        crop                    : Crop name (used to look up root depth)
        current_moisture_percent: Farmer-reported soil moisture (0–100%)
        last_week_irrigation_mm : How much the farmer irrigated last week (mm)
        last_week_rain_mm       : Rainfall received last week (mm)

    Returns:
        Adjusted soil moisture percentage (clamped 0–100).
    """
    root_depth_mm = ROOT_DEPTH.get(crop, 500)

    # Convert reported percent to mm of water in root zone
    current_mm = (current_moisture_percent / 100) * root_depth_mm

    # Weekly evaporation = daily rate × 7 days
    weekly_evaporation = DAILY_EVAPORATION_MM * 7   # ≈ 21 mm/week

    # Apply the formula from the design doc
    updated_mm = current_mm + last_week_irrigation_mm + last_week_rain_mm - weekly_evaporation

    # Make sure moisture stays in valid range (0 → root_depth_mm)
    updated_mm = max(0, min(updated_mm, root_depth_mm))

    # Convert back to percentage
    updated_percent = (updated_mm / root_depth_mm) * 100
    return round(updated_percent, 2)


def is_emergency(crop: str, soil_moisture_percent: float) -> bool:
    """
    Returns True if current soil moisture is below the critical threshold,
    meaning the crop needs immediate emergency irrigation.

    Rule from design doc:
        If soil moisture < critical threshold → irrigate immediately
    """
    threshold = CRITICAL_MOISTURE_PERCENT.get(crop, 30)
    return soil_moisture_percent < threshold
