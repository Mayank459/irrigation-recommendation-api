# utils/scheduler.py
# ─────────────────────────────────────────────────────────────────────────────
# Builds the full 7-day irrigation schedule.
#
# Design doc constraints the scheduler must respect:
#   ✓ Weekly water requirement (ETc × 7)
#   ✓ Rain forecast (avoid rainy days)
#   ✓ Rain clusters (skip cluster days + post-rain delay)
#   ✓ Past irrigation memory (adjust for what was already done)
#   ✓ Soil moisture carryover (high carryover → less urgent)
#   ✓ Crop-specific thresholds
#   ✗ No consecutive irrigation days
#   ✗ Don't schedule on rainy days
#   ✓ Emergency override
# ─────────────────────────────────────────────────────────────────────────────

from typing import List
from config import CROP_ETC, MIN_IRRIGATION_GAP_DAYS
from utils.soil_model import calculate_soil_moisture_after_carryover, is_emergency
from utils.rain_cluster import (
    detect_rain_cluster,
    get_post_rain_skip_days,
    calculate_rain_replacement,
)


def build_weekly_schedule(
    crop: str,
    stage: str,
    current_soil_moisture: float,
    rain_forecast_mm: List[float],
    last_week_irrigation_mm: float,
    last_week_rain_mm: float,
    last_irrigated_day: int,
) -> dict:
    """
    Generates a 7-day irrigation plan.

    Returns a dict matching WeeklySchedule response model.
    """

    # ── Baseline calculations ─────────────────────────────────────────────────
    daily_etc    = CROP_ETC.get(crop, {}).get(stage, 5.0)
    weekly_etc   = round(daily_etc * 7, 2)
    total_rain   = round(sum(rain_forecast_mm), 2)

    updated_moisture = calculate_soil_moisture_after_carryover(
        crop, current_soil_moisture, last_week_irrigation_mm, last_week_rain_mm
    )
    emergency = is_emergency(crop, updated_moisture)

    cluster_detected, cluster_days = detect_rain_cluster(rain_forecast_mm)
    post_rain_days                 = get_post_rain_skip_days(cluster_days)
    rain_covers, remaining_need    = calculate_rain_replacement(
        weekly_etc, rain_forecast_mm, cluster_days
    )

    # ── Day-by-day scheduling ─────────────────────────────────────────────────
    schedule         = []
    water_distributed = 0.0         # Track how much we've scheduled so far
    last_irrigated   = -last_irrigated_day   # Negative = happened before day 1

    for day_idx in range(7):        # day_idx 0 = today, 6 = 7 days from now
        day_num        = day_idx + 1
        rain_today     = rain_forecast_mm[day_idx]

        # Determine if we CAN irrigate today (constraint checks)
        too_soon       = (day_idx - last_irrigated) <= MIN_IRRIGATION_GAP_DAYS
        is_rainy_day   = rain_today >= 5.0             # skip if >5mm rain expected
        in_cluster     = day_idx in cluster_days
        in_post_rain   = day_idx in post_rain_days
        need_met       = water_distributed >= remaining_need

        # --- Decide ---
        if emergency and day_idx == 0:
            # Emergency: force irrigate on day 1 regardless of anything
            irrigate  = True
            amount    = round(remaining_need / 3, 2)  # Heavy dose early
            reason    = f"⚠️ Emergency irrigation: soil moisture critically low ({updated_moisture:.1f}%)."

        elif in_cluster:
            irrigate  = False
            amount    = 0.0
            reason    = f"🌧 Rain cluster active ({rain_today:.1f}mm expected). Rainfall replaces irrigation."

        elif in_post_rain:
            irrigate  = False
            amount    = 0.0
            reason    = "🌱 Post-rain recovery. Allowing soil to aerate before next irrigation."

        elif is_rainy_day:
            irrigate  = False
            amount    = 0.0
            reason    = f"🌦 Rain expected ({rain_today:.1f}mm). Skipping to avoid overwatering."

        elif need_met:
            irrigate  = False
            amount    = 0.0
            reason    = "✅ Weekly water need already met by rain + scheduled irrigations."

        elif too_soon:
            irrigate  = False
            amount    = 0.0
            reason    = f"⏳ Too soon since last irrigation. Maintaining minimum {MIN_IRRIGATION_GAP_DAYS}-day gap."

        else:
            # This day is eligible — schedule irrigation
            irrigate  = True
            # Spread remaining need evenly over eligible days left
            eligible_days_left = sum(
                1 for d in range(day_idx, 7)
                if d not in cluster_days
                and d not in post_rain_days
                and rain_forecast_mm[d] < 5.0
            )
            slice_amount = (remaining_need - water_distributed) / max(eligible_days_left, 1)
            amount       = round(max(0, slice_amount), 2)
            reason       = f"💧 Irrigating {amount}mm to meet weekly crop need."

        if irrigate:
            water_distributed += amount
            last_irrigated     = day_idx

        schedule.append({
            "day":              day_num,
            "irrigate":         irrigate,
            "amount_mm":        amount,
            "rain_expected_mm": round(rain_today, 2),
            "reason":           reason,
        })

    return {
        "crop":                      crop,
        "stage":                     stage,
        "weekly_etc_mm":             weekly_etc,
        "total_rain_mm":             total_rain,
        "rain_cluster_detected":     cluster_detected,
        "emergency_irrigation":      emergency,
        "total_irrigation_planned_mm": round(water_distributed, 2),
        "schedule":                  schedule,
    }
