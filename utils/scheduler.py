# utils/scheduler.py  (updated — now handles 14-day forecast window)
# ─────────────────────────────────────────────────────────────────────────────
# Builds a full 14-day irrigation schedule using the 14-day weather forecast.
#
# Why 14 days instead of 7?
#   • Can see a rain cluster coming on day 11 and pre-adjust today
#   • Better spacing of irrigation events across 2 weeks
#   • Farmer can plan labour and water availability in advance
# ─────────────────────────────────────────────────────────────────────────────

from typing import List
from datetime import datetime, timedelta
from config import CROP_ETC, MIN_IRRIGATION_GAP_DAYS
from utils.soil_model import calculate_soil_moisture_after_carryover, is_emergency
from utils.rain_cluster import (
    detect_rain_cluster,
    get_post_rain_skip_days,
    calculate_rain_replacement,
)
from utils.ml_predictor import predict_irrigation, is_model_loaded


def build_schedule(
    crop: str,
    stage: str,
    current_soil_moisture: float,
    rain_forecast_mm: List[float],          # 14-day list
    last_week_irrigation_mm: float,
    last_week_rain_mm: float,
    last_irrigated_day: int,
    forecast_dates: List[str] = None,       # Optional: date strings for each day
) -> dict:
    """
    Generates a 14-day irrigation plan.

    Args:
        rain_forecast_mm  : 14 daily forecast values (mm). If only 7 given, works too.
        forecast_dates    : Date strings like ["2026-03-20", ...]. Auto-generated if not provided.

    Returns a dict matching WeeklySchedule response model.
    """
    n_days = len(rain_forecast_mm)   # Will be 14

    # ── Baseline calculations ─────────────────────────────────────────────────
    if is_model_loaded():
        weekly_etc = predict_irrigation(
            crop=crop,
            stage=stage,
            soil_moisture=current_soil_moisture,
            weekly_rain_mm=sum(rain_forecast_mm[:7]),
            last_week_irrigation_mm=last_week_irrigation_mm,
        )
        if weekly_etc <= 0.0:
            daily_etc   = CROP_ETC.get(crop, {}).get(stage, 5.0)
            weekly_etc  = round(daily_etc * 7, 2)
    else:
        daily_etc   = CROP_ETC.get(crop, {}).get(stage, 5.0)
        weekly_etc  = round(daily_etc * 7, 2)
        
    total_rain  = round(sum(rain_forecast_mm), 2)

    updated_moisture = calculate_soil_moisture_after_carryover(
        crop, current_soil_moisture, last_week_irrigation_mm, last_week_rain_mm
    )
    emergency = is_emergency(crop, updated_moisture)

    # Cluster detection over 14 days
    cluster_detected, cluster_days = detect_rain_cluster(rain_forecast_mm)
    post_rain_days                 = get_post_rain_skip_days(cluster_days)

    # Water need is weekly — split proportionally across 14 days
    # Two-week water need = 2× weekly ETc
    fortnightly_need     = weekly_etc * 2
    rain_covers, remaining_need = calculate_rain_replacement(
        fortnightly_need, rain_forecast_mm, cluster_days
    )

    # ── Generate forecast dates if not provided ───────────────────────────────
    if forecast_dates is None or len(forecast_dates) < n_days:
        today = datetime.now().date()
        forecast_dates = [(today + timedelta(days=i)).isoformat() for i in range(n_days)]

    # ── Day-by-day scheduling ─────────────────────────────────────────────────
    schedule          = []
    water_distributed = 0.0
    last_irrigated    = -last_irrigated_day   # Negative = happened before day 1

    for day_idx in range(n_days):
        day_num    = day_idx + 1
        rain_today = rain_forecast_mm[day_idx]
        date_str   = forecast_dates[day_idx] if day_idx < len(forecast_dates) else ""

        too_soon     = (day_idx - last_irrigated) <= MIN_IRRIGATION_GAP_DAYS
        is_rainy_day = rain_today >= 5.0
        in_cluster   = day_idx in cluster_days
        in_post_rain = day_idx in post_rain_days
        need_met     = water_distributed >= remaining_need

        if emergency and day_idx == 0:
            irrigate = True
            amount   = round(remaining_need / 4, 2)   # Heavy first dose
            reason   = (
                f"EMERGENCY: Soil moisture critically low ({updated_moisture:.1f}%). "
                "Irrigate immediately."
            )

        elif in_cluster:
            irrigate = False
            amount   = 0.0
            reason   = f"Rain cluster active ({rain_today:.1f}mm expected). Rainfall replaces irrigation."

        elif in_post_rain:
            irrigate = False
            amount   = 0.0
            reason   = "Post-rain recovery. Allowing soil to aerate before next irrigation."

        elif is_rainy_day:
            irrigate = False
            amount   = 0.0
            reason   = f"Rain expected ({rain_today:.1f}mm). Skipping to avoid overwatering."

        elif need_met:
            irrigate = False
            amount   = 0.0
            reason   = "2-week water need already satisfied by rain + scheduled irrigations."

        elif too_soon:
            irrigate = False
            amount   = 0.0
            reason   = f"Too soon since last irrigation. Maintaining minimum {MIN_IRRIGATION_GAP_DAYS}-day gap."

        else:
            irrigate = True
            # Count eligible days remaining to spread water evenly
            eligible_left = sum(
                1 for d in range(day_idx, n_days)
                if d not in cluster_days
                and d not in post_rain_days
                and rain_forecast_mm[d] < 5.0
            )
            slice_mm = (remaining_need - water_distributed) / max(eligible_left, 1)
            amount   = round(max(0, slice_mm), 2)
            reason   = f"Irrigating {amount}mm — spreading 2-week crop water need."

        if irrigate:
            water_distributed += amount
            last_irrigated     = day_idx

        schedule.append({
            "day":              day_num,
            "date":             date_str,
            "irrigate":         irrigate,
            "amount_mm":        amount,
            "rain_expected_mm": round(rain_today, 2),
            "reason":           reason,
        })

    return {
        "crop":                       crop,
        "stage":                      stage,
        "weekly_etc_mm":              weekly_etc,
        "total_rain_14day_mm":        total_rain,
        "rain_cluster_detected":      cluster_detected,
        "emergency_irrigation":       emergency,
        "total_irrigation_planned_mm": round(water_distributed, 2),
        "schedule":                   schedule,
    }
