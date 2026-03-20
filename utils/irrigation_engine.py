# utils/irrigation_engine.py  (updated — accepts pre-fetched weather data)
# ─────────────────────────────────────────────────────────────────────────────
# The core logic engine. Now receives weather data as a dict (pre-fetched
# by main.py from the weather_service) instead of raw list arguments.
# ─────────────────────────────────────────────────────────────────────────────

from typing import List
from config import CROP_ETC
from utils.soil_model import calculate_soil_moisture_after_carryover, is_emergency
from utils.rain_cluster import detect_rain_cluster, get_post_rain_skip_days, calculate_rain_replacement
from utils.ml_predictor import predict_irrigation, is_model_loaded


def get_weekly_etc(crop: str, stage: str) -> float:
    """Weekly water requirement = ETc (mm/day) × 7 days."""
    daily_etc = CROP_ETC.get(crop, {}).get(stage, 5.0)
    return round(daily_etc * 7, 2)


def get_single_day_recommendation(
    crop: str,
    stage: str,
    weather: dict,                          # Full weather dict from weather_service
    last_week_irrigation_mm: float,
    last_irrigated_day: int,
) -> dict:
    """
    Produces a single-day irrigation recommendation using auto-fetched weather.

    Args:
        weather : Dict from weather_service.fetch_all_weather() containing:
                    - soil_moisture_pct   (current soil moisture %)
                    - rain_next_7_mm      (7-day forecast list)
                    - rain_next_14_mm     (14-day forecast list)
                    - last_week.total_rain_mm
                    - last_week.total_evap_mm
    """
    # ── Extract weather data ──────────────────────────────────────────────────
    soil_moisture    = weather["soil_moisture_pct"]
    rain_7day        = weather["rain_next_7_mm"]
    rain_14day       = weather["rain_next_14_mm"]
    last_week_rain   = weather["last_week"]["total_rain_mm"]

    # ── Step 1: Weekly water need ─────────────────────────────────────────────
    # Use ML model if available, otherwise fallback to FAO-56 ETc rules
    if is_model_loaded():
        weekly_etc = predict_irrigation(
            crop=crop,
            stage=stage,
            soil_moisture=soil_moisture,
            weekly_rain_mm=sum(rain_7day),
            last_week_irrigation_mm=last_week_irrigation_mm,
        )
        if weekly_etc <= 0.0:  # Fallback if prediction fails
            weekly_etc = get_weekly_etc(crop, stage)
    else:
        weekly_etc = get_weekly_etc(crop, stage)

    # ── Step 2: Soil moisture carryover ──────────────────────────────────────
    updated_moisture = calculate_soil_moisture_after_carryover(
        crop, soil_moisture, last_week_irrigation_mm, last_week_rain
    )
    emergency = is_emergency(crop, updated_moisture)

    # ── Step 3: Rain cluster over 14 days ────────────────────────────────────
    cluster_found, cluster_days = detect_rain_cluster(rain_14day)
    post_rain_skip_days         = get_post_rain_skip_days(cluster_days)

    # ── Step 4: Rain replacement (7-day window for this week's need) ─────────
    total_rain_7d        = sum(rain_7day)
    rain_covers, remaining = calculate_rain_replacement(
        weekly_etc, rain_7day, [d for d in cluster_days if d < 7]
    )

    # ── Step 5: Today's decision ──────────────────────────────────────────────
    today_is_cluster   = 0 in cluster_days
    today_is_post_rain = 0 in post_rain_skip_days
    too_recent         = last_irrigated_day <= 1

    irrigate_today = False
    amount_mm      = 0.0
    reason         = ""

    if emergency:
        irrigate_today = True
        amount_mm      = round(remaining / 7, 2)
        reason         = (
            f"EMERGENCY: Soil moisture ({updated_moisture:.1f}%) is below the "
            f"critical threshold. Irrigate immediately."
        )
    elif today_is_cluster:
        reason = (
            f"Rain cluster active (3+ days >8mm detected in 14-day forecast). "
            f"Rainfall covers crop need today. Skip irrigation."
        )
    elif today_is_post_rain:
        reason = (
            "Post-rain recovery period. Soil still moist from recent cluster. "
            "Skipping to prevent waterlogging."
        )
    elif too_recent:
        reason = (
            f"Last irrigation was only {last_irrigated_day} day(s) ago. "
            "Maintaining minimum gap between irrigations."
        )
    elif remaining > 0:
        irrigate_today = True
        amount_mm      = round(remaining / 7, 2)
        reason         = (
            f"Crop needs {remaining:.1f}mm more this week "
            f"(after rain covers {rain_covers:.1f}mm). "
            f"Applying {amount_mm}mm today."
        )
    else:
        reason = (
            f"Forecasted rain ({total_rain_7d:.1f}mm) fully covers the "
            f"weekly need ({weekly_etc}mm). No irrigation required."
        )

    return {
        "weekly_etc_mm":           weekly_etc,
        "rain_cluster_detected":   cluster_found,
        "total_rain_7day_mm":      round(total_rain_7d, 2),
        "rain_replaces_mm":        rain_covers,
        "adjusted_need_mm":        remaining,
        "estimated_soil_moisture": updated_moisture,
        "emergency_irrigation":    emergency,
        "irrigate_today":          irrigate_today,
        "irrigation_amount_mm":    amount_mm,
        "reason":                  reason,
    }
