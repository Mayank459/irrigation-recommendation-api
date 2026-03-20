# utils/weather_service.py
# ─────────────────────────────────────────────────────────────────────────────
# Fetches all weather data automatically from Open-Meteo (free, no API key).
#
# What this replaces (farmer no longer types these):
#   • rain_forecast_mm       → 14-day forecast from Open-Meteo
#   • last_week_rain_mm      → Past 7 days from Open-Meteo archive
#   • current_soil_moisture  → Volumetric soil moisture from Open-Meteo
#
# Punjab districts supported:
#   Amritsar, Ludhiana, Jalandhar, Patiala, Bathinda, Mohali, Gurdaspur,
#   Hoshiarpur, Firozpur, Faridkot, Moga, Sangrur, Barnala, Mansa,
#   Fatehgarh Sahib, Rupnagar, Shaheed Bhagat Singh Nagar (Nawanshahr),
#   Tarn Taran, Kapurthala, Pathankot, Fazilka, Muktsar
#
# API Documentation: https://open-meteo.com/en/docs
# ─────────────────────────────────────────────────────────────────────────────

import urllib.request
import json
from datetime import datetime, timedelta
from typing import Tuple, List

# ── Punjab District Coordinates (lat, lon) ────────────────────────────────────
PUNJAB_DISTRICTS = {
    "Amritsar":               (31.634, 74.872),
    "Ludhiana":               (30.901, 75.857),
    "Jalandhar":              (31.327, 75.576),
    "Patiala":                (30.339, 76.386),
    "Bathinda":               (30.210, 74.945),
    "Mohali":                 (30.705, 76.729),
    "Gurdaspur":              (32.039, 75.406),
    "Hoshiarpur":             (31.534, 75.912),
    "Firozpur":               (30.924, 74.613),
    "Faridkot":               (30.673, 74.756),
    "Moga":                   (30.817, 75.171),
    "Sangrur":                (30.245, 75.844),
    "Barnala":                (30.378, 75.546),
    "Mansa":                  (29.988, 75.395),
    "Fatehgarh Sahib":        (30.648, 76.389),
    "Rupnagar":               (30.969, 76.524),
    "Nawanshahr":             (31.124, 76.116),
    "Tarn Taran":             (31.451, 74.928),
    "Kapurthala":             (31.381, 75.381),
    "Pathankot":              (32.274, 75.652),
    "Fazilka":                (30.400, 74.030),
    "Muktsar":                (30.473, 74.516),
}

# Default: Ludhiana (central Punjab)
DEFAULT_DISTRICT = "Ludhiana"

# ── Open-Meteo API URLs ────────────────────────────────────────────────────────
FORECAST_URL  = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL   = "https://archive-api.open-meteo.com/v1/archive"


def _fetch_json(url: str) -> dict:
    """Simple HTTP GET → parse JSON."""
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def get_coordinates(district: str) -> Tuple[float, float]:
    """
    Returns (latitude, longitude) for a Punjab district.
    Falls back to Ludhiana if not found.
    """
    return PUNJAB_DISTRICTS.get(district, PUNJAB_DISTRICTS[DEFAULT_DISTRICT])


def fetch_14day_forecast(district: str) -> dict:
    """
    Fetches 14-day daily forecast for the given Punjab district.

    Returns:
        {
            "dates"           : ["2026-03-20", ...],       # 14 dates
            "rain_mm"         : [4.4, 0.0, ...],           # mm/day
            "evaporation_mm"  : [1.92, 3.44, ...],         # FAO ETo mm/day
        }
    """
    lat, lon = get_coordinates(district)

    url = (
        f"{FORECAST_URL}?latitude={lat}&longitude={lon}"
        f"&daily=precipitation_sum,et0_fao_evapotranspiration"
        f"&forecast_days=14"
        f"&timezone=Asia/Kolkata"
    )

    data   = _fetch_json(url)
    daily  = data["daily"]

    return {
        "dates":          daily["time"],
        "rain_mm":        daily["precipitation_sum"],
        "evaporation_mm": daily["et0_fao_evapotranspiration"],
    }


def fetch_last_week_rain(district: str) -> dict:
    """
    Fetches the actual rainfall and evaporation for the past 7 days
    from the Open-Meteo historical archive.

    Returns:
        {
            "dates"          : ["2026-03-13", ...],
            "rain_mm"        : [0.0, 3.3, 9.8, ...],
            "evaporation_mm" : [4.4, 4.0, ...],
            "total_rain_mm"  : 27.7,
            "total_evap_mm"  : 20.8,
        }
    """
    lat, lon = get_coordinates(district)

    today     = datetime.now().date()
    end_date  = today - timedelta(days=1)           # yesterday (confirmed data)
    start_date = end_date - timedelta(days=6)       # 7 days back

    url = (
        f"{ARCHIVE_URL}?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily=precipitation_sum,et0_fao_evapotranspiration"
        f"&timezone=Asia/Kolkata"
    )

    data   = _fetch_json(url)
    daily  = data["daily"]

    rain_list = daily["precipitation_sum"]
    evap_list = daily["et0_fao_evapotranspiration"]

    return {
        "dates":          daily["time"],
        "rain_mm":        rain_list,
        "evaporation_mm": evap_list,
        "total_rain_mm":  round(sum(rain_list), 2),
        "total_evap_mm":  round(sum(evap_list), 2),
    }


def fetch_soil_moisture(district: str) -> float:
    """
    Fetches current soil moisture from Open-Meteo (hourly, latest reading).

    Open-Meteo gives volumetric water content in m³/m³.
    We average the 0–9 cm depth layers and convert to percentage (×100).

    Typical values:
        0.10 m³/m³ → 10% (very dry)
        0.30 m³/m³ → 30% (moderate)
        0.45 m³/m³ → 45% (wet, near saturation for loam)

    Returns:
        Soil moisture as a percentage (0–100).
    """
    lat, lon = get_coordinates(district)

    url = (
        f"{FORECAST_URL}?latitude={lat}&longitude={lon}"
        f"&hourly=soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm"
        f"&forecast_days=1"
        f"&timezone=Asia/Kolkata"
    )

    data   = _fetch_json(url)
    hourly = data["hourly"]

    # Get the most recent non-None reading from each layer
    def latest_value(values: list) -> float:
        valid = [v for v in values if v is not None]
        return valid[-1] if valid else 0.25   # 25% fallback

    sm_0_1 = latest_value(hourly["soil_moisture_0_to_1cm"])
    sm_1_3 = latest_value(hourly["soil_moisture_1_to_3cm"])
    sm_3_9 = latest_value(hourly["soil_moisture_3_to_9cm"])

    # Average the top 3 layers (representative of root zone near surface)
    avg_volumetric = (sm_0_1 + sm_1_3 + sm_3_9) / 3

    # Convert from m³/m³ to percentage (typical max saturation ≈ 0.45 for Punjab loam)
    MAX_SATURATION = 0.45
    percent = (avg_volumetric / MAX_SATURATION) * 100
    return round(min(percent, 100), 2)


def fetch_all_weather(district: str) -> dict:
    """
    One-stop function: fetches all weather data needed by the API.
    Called once per request — results passed into the irrigation engine.

    Returns:
        {
            "district"            : "Ludhiana",
            "coordinates"         : (30.9, 75.85),
            "soil_moisture_pct"   : 44.2,
            "forecast_14day"      : { dates, rain_mm (14), evaporation_mm (14) },
            "last_week"           : { dates, rain_mm (7), total_rain_mm, total_evap_mm },
            "rain_next_7_mm"      : [... first 7 of forecast ...],
            "rain_next_14_mm"     : [... all 14 ...],
        }
    """
    lat, lon   = get_coordinates(district)
    soil_pct   = fetch_soil_moisture(district)
    forecast   = fetch_14day_forecast(district)
    last_week  = fetch_last_week_rain(district)

    return {
        "district":           district,
        "coordinates":        (lat, lon),
        "soil_moisture_pct":  soil_pct,
        "forecast_14day":     forecast,
        "last_week":          last_week,
        "rain_next_7_mm":     forecast["rain_mm"][:7],
        "rain_next_14_mm":    forecast["rain_mm"],
        "evap_next_14_mm":    forecast["evaporation_mm"],
    }
