# utils/rain_cluster.py
# ─────────────────────────────────────────────────────────────────────────────
# Implements Rainfall Cluster Detection + Rain Replacement Logic.
#
# Design doc rules:
#   Detection : Rain > 8mm for 3+ consecutive days → Rain Cluster
#   Replacement: Rain cluster total counts toward weekly crop water need
#   Post-rain  : Skip irrigation for 2–3 days after cluster ends
# ─────────────────────────────────────────────────────────────────────────────

from typing import List, Tuple
from config import (
    RAIN_CLUSTER_MIN_MM,
    RAIN_CLUSTER_MIN_DAYS,
    POST_RAIN_DELAY_DAYS,
)


def detect_rain_cluster(rain_forecast_mm: List[float]) -> Tuple[bool, List[int]]:
    """
    Scans a 7-day forecast and identifies if a rain cluster exists.

    A rain cluster = 3 or more consecutive days where rain > 8mm/day.

    Args:
        rain_forecast_mm: List of 7 daily rainfall values (mm).

    Returns:
        (cluster_detected, cluster_days)
        - cluster_detected : True/False
        - cluster_days     : List of day indices (0-based) that are in the cluster
    """
    cluster_days = []
    temp_streak = []

    for day_idx, rain in enumerate(rain_forecast_mm):
        if rain >= RAIN_CLUSTER_MIN_MM:
            temp_streak.append(day_idx)          # This day qualifies
        else:
            # Streak broke — check if it was long enough to be a cluster
            if len(temp_streak) >= RAIN_CLUSTER_MIN_DAYS:
                cluster_days.extend(temp_streak)
            temp_streak = []                     # Reset streak

    # Handle a streak that runs to the end of the forecast
    if len(temp_streak) >= RAIN_CLUSTER_MIN_DAYS:
        cluster_days.extend(temp_streak)

    return len(cluster_days) > 0, cluster_days


def get_post_rain_skip_days(cluster_days: List[int]) -> List[int]:
    """
    After a rain cluster ends, return the day indices to skip irrigation
    (the post-rain recovery period).

    Rule: Skip 2 days right after the last cluster day.
    """
    if not cluster_days:
        return []

    last_cluster_day = max(cluster_days)
    skip_days = []

    for offset in range(1, POST_RAIN_DELAY_DAYS + 1):
        day = last_cluster_day + offset
        if day < 7:           # Stay within 7-day window
            skip_days.append(day)

    return skip_days


def calculate_rain_replacement(
    weekly_etc_mm: float,
    rain_forecast_mm: List[float],
    cluster_days: List[int]
) -> Tuple[float, float]:
    """
    Calculates how much of the weekly crop water need is covered by rainfall.

    Design doc example:
        Weekly Need = 48mm, Rain Cluster = 44mm → Remaining = 4mm

    Args:
        weekly_etc_mm    : Total crop water need for the week (mm).
        rain_forecast_mm : 7-day rainfall forecast (mm).
        cluster_days     : Day indices that belong to the rain cluster.

    Returns:
        (rain_covers_mm, remaining_need_mm)
        - rain_covers_mm     : How much rain replaces irrigation need (mm).
        - remaining_need_mm  : Remaining irrigation need after rain (mm).
    """
    # Total weekly rainfall (all 7 days, not just cluster days)
    total_rain = sum(rain_forecast_mm)

    # Rain can replace at most the total weekly need (can't go negative)
    rain_covers = min(total_rain, weekly_etc_mm)
    remaining   = max(0, weekly_etc_mm - rain_covers)

    return round(rain_covers, 2), round(remaining, 2)
