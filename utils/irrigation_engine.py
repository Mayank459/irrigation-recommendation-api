# utils/irrigation_engine.py
# ─────────────────────────────────────────────────────────────────────────────
# The central logic engine. Combines:
#   • ETc-based weekly water requirement
#   • Soil carryover adjustments
#   • Rain replacement (rain cluster)
#   • Emergency irrigation check
#
# Think of this as the "brain" that takes all inputs and returns a single
# daily irrigation recommendation.
# ─────────────────────────────────────────────────────────────────────────────

from typing import List
from config import CROP_ETC
from utils.soil_model import calculate_soil_moisture_after_carryover, is_emergency
from utils.rain_cluster import detect_rain_cluster, get_post_rain_skip_days, calculate_rain_replacement


def get_weekly_etc(crop: str, stage: str) -> float:
    """
    Returns total weekly water requirement for a crop stage.
    Formula: ETc (mm/day) × 7 days
    """
    daily_etc = CROP_ETC.get(crop, {}).get(stage, 5.0)
    return round(daily_etc * 7, 2)


def get_single_day_recommendation(
    crop: str,
    stage: str,
    current_soil_moisture: float,
    rain_forecast_mm: List[float],
    last_week_irrigation_mm: float,
    last_week_rain_mm: float,
    last_irrigated_day: int,
) -> dict:
    """
    Produces a single-day irrigation recommendation.

    Returns a dictionary with all fields needed to fill IrrigationRecommendation.
    """

    # ── Step 1: Weekly water need (from ETc table) ────────────────────────────
    weekly_etc = get_weekly_etc(crop, stage)

    # ── Step 2: Soil moisture carryover ──────────────────────────────────────
    updated_moisture = calculate_soil_moisture_after_carryover(
        crop, current_soil_moisture,
        last_week_irrigation_mm, last_week_rain_mm
    )
    emergency = is_emergency(crop, updated_moisture)

    # ── Step 3: Rain cluster detection ───────────────────────────────────────
    cluster_found, cluster_days = detect_rain_cluster(rain_forecast_mm)
    post_rain_skip_days         = get_post_rain_skip_days(cluster_days)

    # ── Step 4: Rain replacement calculation ─────────────────────────────────
    total_rain      = sum(rain_forecast_mm)
    rain_covers, remaining_need = calculate_rain_replacement(
        weekly_etc, rain_forecast_mm, cluster_days
    )

    # ── Step 5: Today's decision (Day 0 = index 0) ───────────────────────────
    today_is_cluster_day   = 0 in cluster_days
    today_is_post_rain_day = 0 in post_rain_skip_days
    last_irrigation_too_recent = last_irrigated_day <= 1  # irrigated today or yesterday

    # Default: don't irrigate
    irrigate_today = False
    amount_mm      = 0.0
    reason         = ""

    if emergency:
        # EMERGENCY overrides everything — must irrigate right now
        irrigate_today = True
        amount_mm      = round(remaining_need / 7, 2)   # Emergency dose for today
        reason         = (
            f"⚠️ Emergency: Soil moisture ({updated_moisture}%) is below the "
            f"critical threshold. Irrigate immediately."
        )

    elif today_is_cluster_day:
        # Rain cluster today — no need to irrigate
        irrigate_today = False
        amount_mm      = 0.0
        reason         = (
            f"🌧 Rain cluster detected (3+ consecutive days >{8}mm). "
            f"Rainfall covers crop need today. Skip irrigation."
        )

    elif today_is_post_rain_day:
        # Post-rain recovery — let soil aerate
        irrigate_today = False
        amount_mm      = 0.0
        reason         = (
            "🌱 Post-rain recovery period. Soil is still moist from recent rainfall. "
            "Skipping to prevent waterlogging."
        )

    elif last_irrigation_too_recent:
        # Design constraint: no consecutive-day irrigation
        irrigate_today = False
        amount_mm      = 0.0
        reason         = (
            f"⏳ Last irrigation was only {last_irrigated_day} day(s) ago. "
            "Maintaining minimum gap between irrigations."
        )

    elif remaining_need > 0:
        # Normal case — spread remaining need across the week
        # Divide by 7 but only irrigate on eligible days
        irrigate_today = True
        amount_mm      = round(remaining_need / 7, 2)
        reason         = (
            f"✅ Crop needs {remaining_need:.1f}mm more water this week "
            f"(after rain replaces {rain_covers:.1f}mm). "
            f"Applying {amount_mm}mm today."
        )
    else:
        # Rain covers everything
        irrigate_today = False
        amount_mm      = 0.0
        reason         = (
            f"🌧 Forecasted rain ({total_rain:.1f}mm) fully covers the "
            f"weekly need ({weekly_etc}mm). No irrigation required."
        )

    return {
        "crop":                     crop,
        "stage":                    stage,
        "weekly_etc_mm":            weekly_etc,
        "rain_cluster_detected":    cluster_found,
        "total_rain_this_week_mm":  round(total_rain, 2),
        "rain_replaces_mm":         rain_covers,
        "adjusted_need_mm":         remaining_need,
        "estimated_soil_moisture":  updated_moisture,
        "emergency_irrigation":     emergency,
        "irrigate_today":           irrigate_today,
        "irrigation_amount_mm":     amount_mm,
        "reason":                   reason,
    }
